import json
import math
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import eccodes
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from metpy.calc import (
    bulk_shear,
    cape_cin,
    dewpoint_from_relative_humidity,
    el,
    equivalent_potential_temperature,
    lcl,
    lfc,
    lifted_index,
    mixed_layer_cape_cin,
    mixed_parcel,
    mixing_ratio_from_relative_humidity,
    parcel_profile,
    potential_temperature,
    precipitable_water,
    specific_humidity_from_mixing_ratio,
    vapor_pressure,
    wet_bulb_temperature,
    wind_direction,
    wind_speed,
)
from metpy.plots import Hodograph, SkewT
from metpy.units import units

NOMADS_FILTER = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
PRESSURE_LEVELS = [
    1000, 975, 950, 925, 900, 850, 800, 750, 700, 650,
    600, 550, 500, 450, 400, 350, 300, 250, 200, 150, 100,
]


def resolve_run(date_str: str, run_str: str):
    if date_str and date_str.lower() not in ("auto", "latest"):
        return date_str.replace("-", ""), str(run_str or "00").zfill(2)
    ref = datetime.now(timezone.utc) - timedelta(hours=5)
    cycle = (ref.hour // 6) * 6
    return ref.strftime("%Y%m%d"), f"{cycle:02d}"


def normalize_hour(hour_val) -> int:
    h = int(hour_val)
    h = max(0, min(384, h))
    if h > 120:
        h = round(h / 3) * 3
    return h


def _to_scalar(val) -> float:
    """Safely extracts a Python float from MetPy Quantity / 0D or 1D NumPy arrays."""
    if val is None:
        return float("nan")
    if hasattr(val, "magnitude"):
        val = val.magnitude
    arr = np.atleast_1d(np.asarray(val, dtype=np.float64))
    return float(arr[0]) if arr.size > 0 else float("nan")


def fetch_point_grib(ymd: str, run_hh: str, fhr: int, lat: float, lon: float, work_dir: Path) -> Path:
    lon_min = max(-180.0, lon - 0.5)
    lon_max = min(360.0, lon + 0.5)
    lat_min = max(-90.0, lat - 0.5)
    lat_max = min(90.0, lat + 0.5)

    params = [
        ("file", f"gfs.t{run_hh}z.pgrb2.0p25.f{fhr:03d}"),
        ("var_TMP", "on"),
        ("var_RH", "on"),
        ("var_UGRD", "on"),
        ("var_VGRD", "on"),
        ("var_HGT", "on"),
        ("var_PRES", "on"),
        ("lev_surface", "on"),
        ("lev_2_m_above_ground", "on"),
        ("lev_10_m_above_ground", "on"),
    ]
    for p in PRESSURE_LEVELS:
        params.append((f"lev_{p}_mb", "on"))
    params.extend([
        ("subregion", ""),
        ("leftlon", f"{lon_min:.2f}"),
        ("rightlon", f"{lon_max:.2f}"),
        ("toplat", f"{lat_max:.2f}"),
        ("bottomlat", f"{lat_min:.2f}"),
        ("dir", f"/gfs.{ymd}/{run_hh}/atmos"),
    ])

    url = f"{NOMADS_FILTER}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "wxmaps.net/1.0"})

    last_err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            if len(raw) >= 200 and raw.startswith(b"GRIB"):
                out_path = work_dir / "sounding.grib2"
                out_path.write_bytes(raw)
                return out_path
            last_err = RuntimeError(f"GFS verisi bulunamadi ({ymd} {run_hh}Z +{fhr:03d}h).")
        except Exception as e:
            last_err = e
        time.sleep(2 * (attempt + 1))

    raise RuntimeError(f"GFS sounding indirilemedi: {last_err}")


def extract_profile_from_grib(grib_path: Path, target_lat: float, target_lon: float):
    profile = {p: {} for p in PRESSURE_LEVELS}
    sfc = {}
    grid_lat = target_lat
    grid_lon = target_lon

    with open(grib_path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                try:
                    eccodes.codes_set(gid, "missingValue", -9999.0)
                except Exception:
                    pass
                short_name = str(eccodes.codes_get(gid, "shortName")).lower()
                type_of_level = str(eccodes.codes_get(gid, "typeOfLevel"))
                level = int(eccodes.codes_get(gid, "level"))
                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
                lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                lon2 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
                vals = eccodes.codes_get_values(gid).astype(np.float64).reshape((nj, ni))

                if lat1 > lat2:
                    vals = vals[::-1, :]
                    lats = np.linspace(lat2, lat1, nj)
                else:
                    lats = np.linspace(lat1, lat2, nj)

                if lon1 > lon2:
                    lons = np.linspace(lon1 - 360.0, lon2, ni)
                elif target_lon < 0 and lon1 > 180.0:
                    lons = np.linspace(lon1 - 360.0, lon2 - 360.0, ni)
                else:
                    lons = np.linspace(lon1, lon2, ni)

                ilat = int(np.argmin(np.abs(lats - target_lat)))
                ilon = int(np.argmin(np.abs(lons - target_lon)))
                val = float(vals[ilat, ilon])
                if not np.isfinite(val) or abs(val + 9999.0) < 1.0 or abs(val) > 1e15:
                    continue

                grid_lat = float(lats[ilat])
                grid_lon = float(lons[ilon])

                if type_of_level == "surface":
                    if short_name in ("sp", "pres"):
                        sfc["P"] = val / 100.0  # hPa
                    elif short_name in ("orog", "gh", "hgt"):
                        sfc["HGT"] = val
                elif type_of_level == "heightAboveGround":
                    if level == 2:
                        if short_name in ("2t", "t", "tmp"):
                            sfc["T"] = val - 273.15
                        elif short_name in ("2r", "r", "rh"):
                            sfc["RH"] = max(1.0, min(100.0, val))
                    elif level == 10:
                        if short_name in ("10u", "u", "ugrd"):
                            sfc["U"] = val
                        elif short_name in ("10v", "v", "vgrd"):
                            sfc["V"] = val
                elif type_of_level == "isobaricInhPa" and level in profile:
                    if short_name in ("t", "tmp"):
                        profile[level]["T"] = val - 273.15
                    elif short_name in ("r", "rh"):
                        profile[level]["RH"] = max(1.0, min(100.0, val))
                    elif short_name in ("u", "ugrd"):
                        profile[level]["U"] = val
                    elif short_name in ("v", "vgrd"):
                        profile[level]["V"] = val
                    elif short_name in ("gh", "hgt"):
                        profile[level]["HGT"] = val
            finally:
                eccodes.codes_release(gid)

    # Preserve model 1000/500 hPa heights for thickness even over elevated terrain
    raw_z1000 = profile.get(1000, {}).get("HGT", np.nan)
    raw_z500 = profile.get(500, {}).get("HGT", np.nan)

    p_list, t_list, rh_list, u_list, v_list, z_list = [], [], [], [], [], []
    sfc_pres = sfc.get("P")
    has_full_sfc = (
        sfc_pres is not None
        and 450.0 <= sfc_pres <= 1085.0
        and all(k in sfc for k in ("T", "RH", "U", "V"))
    )

    # Collect valid isobaric levels strictly above the surface
    iso_rows = []
    for p_lvl in PRESSURE_LEVELS:
        if has_full_sfc and p_lvl >= sfc_pres - 3.0:
            continue
        elif (not has_full_sfc) and sfc_pres is not None and p_lvl > sfc_pres + 5.0:
            continue
        rec = profile[p_lvl]
        if all(k in rec for k in ("T", "RH", "U", "V", "HGT")):
            iso_rows.append((float(p_lvl), rec["T"], rec["RH"], rec["U"], rec["V"], rec["HGT"]))

    if has_full_sfc:
        if "HGT" in sfc:
            sfc_hgt = float(sfc["HGT"])
        elif iso_rows:
            # Hydrostatic fallback (~8.3 m/hPa near surface)
            p_next, t_next, _, _, _, z_next = iso_rows[0]
            t_mean_k = 0.5 * (sfc["T"] + t_next) + 273.15
            sfc_hgt = float(z_next - (287.05 * t_mean_k / 9.80665) * math.log(sfc_pres / p_next))
        else:
            sfc_hgt = 0.0

        p_list.append(float(sfc_pres))
        t_list.append(float(sfc["T"]))
        rh_list.append(float(sfc["RH"]))
        u_list.append(float(sfc["U"]))
        v_list.append(float(sfc["V"]))
        z_list.append(sfc_hgt)

    for p_lvl, t_val, rh_val, u_val, v_val, z_val in iso_rows:
        p_list.append(p_lvl)
        t_list.append(t_val)
        rh_list.append(rh_val)
        u_list.append(u_val)
        v_list.append(v_val)
        z_list.append(z_val)

    if len(p_list) < 6:
        raise RuntimeError("Yeterli basinc seviyesi bulunamadi.")

    return (
        np.array(p_list) * units.hPa,
        np.array(t_list) * units.degC,
        np.array(rh_list) * units.percent,
        np.array(u_list) * units("m/s"),
        np.array(v_list) * units("m/s"),
        np.array(z_list) * units.meter,
        grid_lat,
        grid_lon,
        {"raw_z1000": raw_z1000, "raw_z500": raw_z500, "has_true_sfc": has_full_sfc},
    )


def interp_at_p(p_arr, val_arr, target_p):
    p_vals = p_arr.to("hPa").m
    if target_p > p_vals[0] or target_p < p_vals[-1]:
        return np.nan
    return float(np.interp(target_p, p_vals[::-1], val_arr[::-1]))


def find_zero_level(p_arr, t_arr):
    p_m = p_arr.to("hPa").m
    t_m = t_arr.to("degC").m
    for i in range(len(t_m) - 1):
        if t_m[i] >= 0.0 and t_m[i + 1] <= 0.0:
            if abs(t_m[i] - t_m[i + 1]) < 1e-6:
                return float(p_m[i])
            frac = (0.0 - t_m[i]) / (t_m[i + 1] - t_m[i])
            return float(p_m[i] + frac * (p_m[i + 1] - p_m[i]))
    return np.nan


def fmt_val(v, fmt="{:.0f}", suffix=""):
    try:
        f = _to_scalar(v)
        if not np.isfinite(f):
            return "N/A"
        return fmt.format(f) + suffix
    except Exception:
        return "N/A"


def compute_hodograph_range(u_vals: np.ndarray, v_vals: np.ndarray) -> tuple[int, int]:
    """Computes dynamic hodograph component_range and grid increment so jet winds never clip."""
    finite_u = u_vals[np.isfinite(u_vals)]
    finite_v = v_vals[np.isfinite(v_vals)]
    if finite_u.size == 0 and finite_v.size == 0:
        return 60, 20
    max_comp = float(max(
        np.max(np.abs(finite_u)) if finite_u.size else 0.0,
        np.max(np.abs(finite_v)) if finite_v.size else 0.0,
    ))
    comp_range = max(60, int(math.ceil((max_comp + 12.0) / 20.0) * 20))
    increment = 20 if comp_range <= 100 else (30 if comp_range <= 150 else 40)
    return comp_range, increment


def resolve_marker_positions(markers: list[tuple[float, str, str]], min_log_gap: float = 0.078) -> list[tuple[float, float, str, str]]:
    """
    Prevents overlapping text labels on the right side of the Skew-T diagram.
    Returns list of (true_p, display_p, label, color).
    """
    valid = [
        (float(pv), lbl, col)
        for pv, lbl, col in markers
        if np.isfinite(pv) and 115.0 <= pv <= 1035.0
    ]
    if not valid:
        return []
    # Sort from highest altitude (lowest pressure) to lowest altitude (highest pressure)
    valid.sort(key=lambda item: item[0])
    placed = []
    last_log_p = -1e9
    for true_p, lbl, col in valid:
        disp_log = math.log(true_p)
        if disp_log - last_log_p < min_log_gap:
            disp_log = last_log_p + min_log_gap
        disp_p = min(1035.0, math.exp(disp_log))
        last_log_p = math.log(disp_p)
        placed.append((true_p, disp_p, lbl, col))
    return placed


def plot_skewt_meted(
    p, T, rh, u, v, z,
    location_name: str, grid_lat: float, grid_lon: float,
    ymd: str, run_hh: str, fhr: int, out_png: Path,
    extra_meta: dict | None = None,
):
    extra_meta = extra_meta or {}
    Td = dewpoint_from_relative_humidity(T, rh)
    u_kt = u.to("knots")
    v_kt = v.to("knots")

    # Wet-bulb temperature
    try:
        Tw = wet_bulb_temperature(p, T, Td)
    except Exception:
        Tw = None

    # Surface-based parcel
    sb_prof = parcel_profile(p, T[0], Td[0]).to("degC")
    sb_lcl_p, _ = lcl(p[0], T[0], Td[0])
    try:
        sb_lfc_p, _ = lfc(p, T, Td, sb_prof)
    except Exception:
        sb_lfc_p = np.nan * units.hPa
    try:
        sb_el_p, _ = el(p, T, Td, sb_prof)
    except Exception:
        sb_el_p = np.nan * units.hPa
    try:
        sb_cape, sb_cin = cape_cin(p, T, Td, sb_prof)
    except Exception:
        sb_cape, sb_cin = 0.0 * units("J/kg"), 0.0 * units("J/kg")

    # Mixed-layer (lowest 100 hPa) parcel
    try:
        ml_p, ml_t, ml_td = mixed_parcel(p, T, Td, depth=100 * units.hPa)
        ml_prof = parcel_profile(p, ml_t, ml_td).to("degC")
        ml_lcl_p, _ = lcl(ml_p, ml_t, ml_td)
        ml_lfc_p, _ = lfc(p, T, Td, ml_prof)
        ml_el_p, _ = el(p, T, Td, ml_prof)
        ml_cape, ml_cin = mixed_layer_cape_cin(p, T, Td, depth=100 * units.hPa)
    except Exception:
        ml_prof = None
        ml_lcl_p = ml_lfc_p = ml_el_p = np.nan * units.hPa
        ml_cape, ml_cin = np.nan * units("J/kg"), np.nan * units("J/kg")

    # Indices (NumPy 2.0-safe scalar extraction)
    try:
        li_sb = _to_scalar(lifted_index(p, T, sb_prof).to("delta_degC"))
    except Exception:
        li_sb = np.nan
    try:
        li_ml = _to_scalar(lifted_index(p, T, ml_prof).to("delta_degC")) if ml_prof is not None else np.nan
    except Exception:
        li_ml = np.nan

    t850 = interp_at_p(p, T.to("degC").m, 850.0)
    td850 = interp_at_p(p, Td.to("degC").m, 850.0)
    t700 = interp_at_p(p, T.to("degC").m, 700.0)
    td700 = interp_at_p(p, Td.to("degC").m, 700.0)
    t500 = interp_at_p(p, T.to("degC").m, 500.0)

    k_index = (t850 - t500) + td850 - (t700 - td700) if all(np.isfinite([t850, t500, td850, t700, td700])) else np.nan
    total_totals = (t850 - t500) + (td850 - t500) if all(np.isfinite([t850, td850, t500])) else np.nan

    # SWEAT index (strict finite guard when 850 hPa is underground)
    try:
        u850 = interp_at_p(p, u_kt.m, 850.0)
        v850 = interp_at_p(p, v_kt.m, 850.0)
        u500 = interp_at_p(p, u_kt.m, 500.0)
        v500 = interp_at_p(p, v_kt.m, 500.0)
        if all(np.isfinite([td850, total_totals, u850, v850, u500, v500])):
            f8 = math.hypot(u850, v850)
            f5 = math.hypot(u500, v500)
            d8 = (math.degrees(math.atan2(-u850, -v850)) + 360.0) % 360.0
            d5 = (math.degrees(math.atan2(-u500, -v500)) + 360.0) % 360.0
            s_term = 0.0
            if 130 <= d8 <= 250 and 210 <= d5 <= 310 and (d5 - d8) > 0 and f8 >= 15 and f5 >= 15:
                s_term = 125.0 * (math.sin(math.radians(d5 - d8)) + 0.2)
            sweat = 12.0 * max(td850, 0.0) + 20.0 * max(total_totals - 49.0, 0.0) + 2.0 * f8 + f5 + s_term
        else:
            sweat = np.nan
    except Exception:
        sweat = np.nan

    # 0-6 km Bulk Shear & BRN
    z_agl = (z - z[0]).to("meter")
    z_agl_m = z_agl.m
    try:
        su, sv = bulk_shear(p, u, v, height=z_agl, depth=6000 * units.meter)
        shear6_ms = float(np.hypot(_to_scalar(su.to("m/s")), _to_scalar(sv.to("m/s"))))
        shear6_kt = float(np.hypot(_to_scalar(su.to("knots")), _to_scalar(sv.to("knots"))))
        brn_shear = 0.5 * (shear6_ms ** 2)
        brn = _to_scalar(sb_cape.to("J/kg")) / brn_shear if brn_shear > 0.5 else np.nan
    except Exception:
        shear6_kt = brn_shear = brn = np.nan

    # Thickness 1000-500 hPa (uses extrapolated model 1000 hPa height over elevated terrain)
    z1000 = interp_at_p(p, z.to("meter").m, 1000.0)
    z500 = interp_at_p(p, z.to("meter").m, 500.0)
    if not np.isfinite(z1000):
        z1000 = float(extra_meta.get("raw_z1000", np.nan))
    if not np.isfinite(z500):
        z500 = float(extra_meta.get("raw_z500", np.nan))
    thickness = (z500 - z1000) if np.isfinite(z1000) and np.isfinite(z500) else np.nan

    # Freezing level & Wet-bulb 0 level
    frz_p = find_zero_level(p, T)
    wb0_p = find_zero_level(p, Tw) if Tw is not None else np.nan

    # Precipitable water & surface moisture
    try:
        pwat_mm = _to_scalar(precipitable_water(p, Td).to("mm"))
    except Exception:
        pwat_mm = np.nan

    mr0 = _to_scalar(mixing_ratio_from_relative_humidity(p[0], T[0], rh[0]).to("g/kg"))
    sh0 = _to_scalar(specific_humidity_from_mixing_ratio(mr0 * units("g/kg")).to("g/kg"))
    vp0 = _to_scalar(vapor_pressure(p[0], mr0 * units("g/kg")).to("hPa"))
    theta0 = _to_scalar(potential_temperature(p[0], T[0]).to("K"))
    thetae0 = _to_scalar(equivalent_potential_temperature(p[0], T[0], Td[0]).to("K"))
    sfc_p_val = _to_scalar(p[0].to("hPa"))
    sfc_z_val = _to_scalar(z[0].to("meter"))

    # --- FIGURE LAYOUT (MetEd Skew-T Style with Clean 2-Line Header) ---
    fig = plt.figure(figsize=(13.6, 9.8), dpi=130, facecolor="white")
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[2.12, 1.0],
        height_ratios=[1.05, 1.95],
        left=0.055, right=0.985, top=0.912, bottom=0.058,
        wspace=0.09, hspace=0.09,
    )

    # Non-overlapping 2-line header
    init_dt = datetime.strptime(f"{ymd}{run_hh}", "%Y%m%d%H")
    valid_dt = init_dt + timedelta(hours=fhr)
    loc_clean = (location_name[:58] + "...") if len(location_name) > 61 else location_name
    loc_label = f"{loc_clean} ({grid_lat:.2f}°, {grid_lon:.2f}°)" if loc_clean else f"Point ({grid_lat:.2f}°, {grid_lon:.2f}°)"
    sfc_note = f"Sfc: {sfc_p_val:.0f} hPa ({sfc_z_val:.0f} m)" if extra_meta.get("has_true_sfc") else f"Base: {sfc_p_val:.0f} hPa"

    fig.text(
        0.055, 0.964,
        f"Skew-T Log-P Sounding — {loc_label}",
        fontsize=12.8, fontweight="bold", color="#0f2a47", ha="left",
    )
    fig.text(
        0.985, 0.964,
        "wxmaps.net",
        fontsize=11.5, fontweight="bold", color="#0f2a47", ha="right",
    )
    fig.text(
        0.055, 0.936,
        f"NOAA GFS 0.25° | Init: {init_dt.strftime('%Y-%m-%d %H:%M')} UTC | "
        f"Valid: {valid_dt.strftime('%a %Y-%m-%d %H:%M')} UTC (+{fhr:03d}h) | {sfc_note}",
        fontsize=9.6, color="#475569", ha="left",
    )

    # 1) SKEW-T (Left spanning both rows)
    skew = SkewT(fig, rotation=45, subplot=gs[:, 0])
    skew.ax.set_facecolor("white")

    # Subtle CAPE / CIN shading when convective energy is present
    sb_cape_val = _to_scalar(sb_cape.to("J/kg"))
    if np.isfinite(sb_cape_val) and sb_cape_val > 10.0:
        try:
            skew.shade_cape(p, T, sb_prof, color="#fecaca", alpha=0.35)
            skew.shade_cin(p, T, sb_prof, Td, color="#bfdbfe", alpha=0.30)
        except Exception:
            pass

    skew.plot(p, T, color="#dc2626", linewidth=2.5, label="Temperature")
    skew.plot(p, Td, color="#15803d", linewidth=2.5, label="Dewpoint")
    if Tw is not None:
        skew.plot(p, Tw, color="#2563eb", linewidth=1.5, label="Wet-Bulb")
    skew.plot(p, sb_prof, color="#6b7280", linewidth=1.9, linestyle="-", label="SB Parcel")
    if ml_prof is not None:
        skew.plot(p, ml_prof, color="#6b7280", linewidth=1.6, linestyle="--", label="ML Parcel")

    # Background reference lines (MetEd colors)
    skew.plot_dry_adiabats(t0=np.arange(-40, 200, 10) * units.degC, color="#f5c96b", alpha=0.65, linewidth=0.9)
    skew.plot_moist_adiabats(t0=np.arange(-10, 45, 5) * units.degC, color="#7dd3fc", alpha=0.65, linewidth=0.9, linestyle="--")
    skew.plot_mixing_lines(pressure=np.linspace(1000, 300, 20) * units.hPa, color="#86efac", alpha=0.7, linewidth=0.9, linestyle="--")

    # Wind barbs on the right edge
    skew.plot_barbs(p, u_kt, v_kt, xloc=1.02, length=6.0, linewidth=0.8, color="#1e293b")

    # Dynamic axis limits for high-pressure or extreme thermal regimes
    y_bot = max(1050, int(math.ceil((sfc_p_val + 15.0) / 25.0) * 25)) if np.isfinite(sfc_p_val) else 1050
    t_sfc_c = _to_scalar(T[0].to("degC"))
    x_min = min(-45, int(math.floor((t_sfc_c - 15.0) / 5.0) * 5)) if np.isfinite(t_sfc_c) and t_sfc_c < -32 else -45
    x_max = max(50, int(math.ceil((t_sfc_c + 12.0) / 5.0) * 5)) if np.isfinite(t_sfc_c) and t_sfc_c > 42 else 50

    skew.ax.set_ylim(y_bot, 100)
    skew.ax.set_xlim(x_min, x_max)
    skew.ax.set_yticks([1000, 925, 850, 700, 600, 500, 400, 300, 200, 100])
    skew.ax.set_yticklabels(["1000", "925", "850", "700", "600", "500", "400", "300", "200", "100"], fontsize=9, fontweight="bold")
    skew.ax.set_ylabel("Pressure (hPa)", fontsize=9.5, fontweight="bold", color="#0f2a47")
    skew.ax.set_xlabel("Temperature (°C)", fontsize=9.5, fontweight="bold", color="#0f2a47")
    skew.ax.grid(True, which="major", color="#cbd5e1", linewidth=0.6)

    # Anti-overlap level markers on the right side of the Skew-T (all standardized to hPa)
    raw_markers = [
        (_to_scalar(sb_lcl_p.to("hPa") if hasattr(sb_lcl_p, "to") else sb_lcl_p), "(LCL)", "#0f172a"),
        (_to_scalar(sb_lfc_p.to("hPa") if hasattr(sb_lfc_p, "to") else sb_lfc_p), "(LFC)", "#0f172a"),
        (_to_scalar(sb_el_p.to("hPa") if hasattr(sb_el_p, "to") else sb_el_p), "(EL)", "#0f172a"),
        (_to_scalar(frz_p), "(0°C)", "#0284c7"),
        (_to_scalar(wb0_p), "(WB 0°)", "#1d4ed8"),
    ]
    for true_p, disp_p, lbl, col in resolve_marker_positions(raw_markers):
        skew.ax.annotate(
            f"{true_p:.0f} hPa {lbl}",
            xy=(0.985, true_p), xycoords=("axes fraction", "data"),
            xytext=(0.955, disp_p), textcoords=("axes fraction", "data"),
            ha="right", va="center", fontsize=7.6, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.85),
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.8),
        )

    # 2) HODOGRAPH (Top Right — Dynamic Range + Exact Interpolated Altitude Dots)
    ax_hod = fig.add_subplot(gs[0, 1])
    comp_range, hod_inc = compute_hodograph_range(u_kt.m, v_kt.m)
    h = Hodograph(ax_hod, component_range=comp_range)
    h.add_grid(increment=hod_inc, color="#cbd5e1", linewidth=0.8)

    # Color-coded hodograph by altitude (0-3km blue, 3-6km green, 6-9km orange, >9km slate)
    u_m = u_kt.m
    v_m = v_kt.m
    try:
        h.plot_colormapped(
            u_kt, v_kt, z_agl,
            intervals=np.array([0, 3000, 6000, 9000, 30000]) * units.meter,
            colors=["#2563eb", "#16a34a", "#f59e0b", "#64748b"],
            linewidth=1.8,
        )
    except Exception:
        h.plot(u_kt, v_kt, color="#64748b", linewidth=1.7)

    # Interpolate exact 1, 3, 6 km AGL wind points on the hodograph
    if len(z_agl_m) >= 2 and np.all(np.diff(z_agl_m) > -50.0):
        order = np.argsort(z_agl_m)
        z_s, u_s, v_s = z_agl_m[order], u_m[order], v_m[order]
        for km, col in [(1000.0, "#2563eb"), (3000.0, "#16a34a"), (6000.0, "#f59e0b")]:
            if z_s[0] <= km <= z_s[-1]:
                ui = float(np.interp(km, z_s, u_s))
                vi = float(np.interp(km, z_s, v_s))
                ax_hod.scatter(ui, vi, color=col, s=30, zorder=6, edgecolors="#0f172a", linewidths=0.7)

    ax_hod.set_title("Hodograph (kt)  [Blue: 1km, Green: 3km, Orange: 6km]", fontsize=8.2, fontweight="bold", color="#0f2a47", pad=4)
    ax_hod.tick_params(labelsize=7.5)

    # 3) INDICES TABLE (Bottom Right — MetEd Style, Standardized hPa)
    ax_tbl = fig.add_subplot(gs[1, 1])
    ax_tbl.axis("off")

    rows = [
        ("Surface Pressure", fmt_val(sfc_p_val, "{:.0f}", " hPa")),
        ("EL", fmt_val(sb_el_p.to("hPa") if hasattr(sb_el_p, "to") else sb_el_p, "{:.0f}", " hPa")),
        ("EL (mixed)", fmt_val(ml_el_p.to("hPa") if hasattr(ml_el_p, "to") else ml_el_p, "{:.0f}", " hPa")),
        ("LFC", fmt_val(sb_lfc_p.to("hPa") if hasattr(sb_lfc_p, "to") else sb_lfc_p, "{:.0f}", " hPa")),
        ("LFC (mixed)", fmt_val(ml_lfc_p.to("hPa") if hasattr(ml_lfc_p, "to") else ml_lfc_p, "{:.0f}", " hPa")),
        ("LCL", fmt_val(sb_lcl_p.to("hPa") if hasattr(sb_lcl_p, "to") else sb_lcl_p, "{:.0f}", " hPa")),
        ("LCL (mixed)", fmt_val(ml_lcl_p.to("hPa") if hasattr(ml_lcl_p, "to") else ml_lcl_p, "{:.0f}", " hPa")),
        ("SBCAPE", fmt_val(sb_cape.to("J/kg"), "{:.0f}", " J/kg")),
        ("MLCAPE", fmt_val(ml_cape.to("J/kg") if hasattr(ml_cape, "to") else ml_cape, "{:.0f}", " J/kg")),
        ("CIN", fmt_val(sb_cin.to("J/kg"), "{:.0f}", " J/kg")),
        ("MLCIN", fmt_val(ml_cin.to("J/kg") if hasattr(ml_cin, "to") else ml_cin, "{:.0f}", " J/kg")),
        ("Bulk Richardson Num.", fmt_val(brn, "{:.0f}")),
        ("BRN Shear", fmt_val(brn_shear, "{:.0f}", " m²/s²")),
        ("Shear 0–6 km", fmt_val(shear6_kt, "{:.0f}", " kt")),
        ("Lifted Index", fmt_val(li_sb, "{:.1f}")),
        ("Lifted Index (mixed)", fmt_val(li_ml, "{:.1f}")),
        ("K Index", fmt_val(k_index, "{:.0f}")),
        ("Total Totals", fmt_val(total_totals, "{:.0f}")),
        ("SWEAT", fmt_val(sweat, "{:.0f}")),
        ("Thickness (1000-500)", fmt_val(thickness, "{:.0f}", " m")),
        ("Wet-Bulb 0°", fmt_val(wb0_p, "{:.0f}", " hPa")),
        ("Freezing Lvl", fmt_val(frz_p, "{:.0f}", " hPa")),
        ("Precipitable Water", fmt_val(pwat_mm, "{:.1f}", " mm")),
        ("Relative Humidity", fmt_val(rh[0].m, "{:.1f}", " %")),
        ("Mixing Ratio", fmt_val(mr0, "{:.2f}", " g/kg")),
        ("Vapor Pres", fmt_val(vp0, "{:.2f}", " hPa")),
        ("Spec Hum", fmt_val(sh0, "{:.2f}", " g/kg")),
        ("Theta", fmt_val(theta0, "{:.1f}", " K")),
        ("ThetaE", fmt_val(thetae0, "{:.1f}", " K")),
    ]

    table = ax_tbl.table(
        cellText=rows,
        colWidths=[0.62, 0.38],
        loc="center",
        cellLoc="right",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.8)
    table.scale(1.0, 1.01)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.5)
        cell.set_facecolor("#f8fafc" if r % 2 == 0 else "#ffffff")
        if c == 0:
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color("#1e293b")
        else:
            cell.get_text().set_color("#0f2a47")

    fig.text(
        0.055, 0.014,
        "Source: NOAA GFS 0.25° | Red: T, Green: Td, Blue: Wet-Bulb, Gray: SB Parcel, Dashed: ML Parcel",
        fontsize=8.5, color="#475569",
    )
    fig.text(
        0.985, 0.014,
        "wxmaps.net",
        fontsize=10, fontweight="bold", color="#0f2a47", ha="right",
    )

    fig.savefig(out_png, dpi=130, facecolor="white")
    plt.close(fig)

    return {
        "SurfacePressure": fmt_val(sfc_p_val, "{:.0f}", " hPa"),
        "SBCAPE": fmt_val(sb_cape.to("J/kg"), "{:.0f}", " J/kg"),
        "MLCAPE": fmt_val(ml_cape.to("J/kg") if hasattr(ml_cape, "to") else ml_cape, "{:.0f}", " J/kg"),
        "LCL": fmt_val(sb_lcl_p.to("hPa") if hasattr(sb_lcl_p, "to") else sb_lcl_p, "{:.0f}", " hPa"),
        "PWAT": fmt_val(pwat_mm, "{:.1f}", " mm"),
    }


def main():
    job_id = re.sub(r"[^A-Za-z0-9_-]", "", os.environ.get("JOB_ID", "skw_test"))[:32]
    lat = max(-90.0, min(90.0, float(os.environ.get("LAT", "48.14"))))
    lon = max(-180.0, min(360.0, float(os.environ.get("LON", "11.58"))))
    loc_name = os.environ.get("LOCATION", "").strip()[:80]
    ymd, run_hh = resolve_run(os.environ.get("DATE", "auto"), os.environ.get("RUN", "00"))
    fhr = normalize_hour(os.environ.get("HOUR", "24"))
    is_public = os.environ.get("PUBLIC", "true").lower() not in ("0", "false", "no")
    custom_title = os.environ.get("TITLE", "").strip()[:140]

    work_dir = Path("/tmp/skewt_work")
    out_dir = Path("/tmp/out")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loc_disp = loc_name if loc_name else f"{lat:.2f}°, {lon:.2f}°"
    meta = {
        "id": job_id,
        "status": "error",
        "type": "skewt",
        "title": custom_title or f"Skew-T Sounding — {loc_disp} | {ymd} {run_hh}Z +{fhr:03d}h",
        "location": loc_name,
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "date": ymd,
        "run": run_hh,
        "hour": fhr,
        "public": is_public,
        "custom_script": False,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "error": "",
    }

    try:
        grib_path = fetch_point_grib(ymd, run_hh, fhr, lat, lon, work_dir)
        p, T, rh, u, v, z, glat, glon, extra_meta = extract_profile_from_grib(grib_path, lat, lon)
        dst_png = out_dir / f"{job_id}.png"
        summary = plot_skewt_meted(
            p, T, rh, u, v, z, loc_name, glat, glon, ymd, run_hh, fhr, dst_png, extra_meta=extra_meta
        )
        meta["status"] = "ok"
        meta["image"] = f"output/{job_id}.png"
        meta["summary"] = summary
    except Exception as exc:
        meta["error"] = str(exc)

    (out_dir / f"{job_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {job_id} status={meta['status']}")


if __name__ == "__main__":
    main()
