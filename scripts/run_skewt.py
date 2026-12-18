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
    mixed_layer_parcel,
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
    sfc_pres = None
    grid_lat = target_lat
    grid_lon = target_lon

    with open(grib_path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                short_name = str(eccodes.codes_get(gid, "shortName"))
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
                grid_lat = float(lats[ilat])
                grid_lon = float(lons[ilon])

                if type_of_level == "surface" and short_name in ("sp", "pres"):
                    sfc_pres = val / 100.0  # hPa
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

    p_list, t_list, rh_list, u_list, v_list, z_list = [], [], [], [], [], []
    for p in PRESSURE_LEVELS:
        if sfc_pres is not None and p > sfc_pres + 5.0:
            continue
        rec = profile[p]
        if all(k in rec for k in ("T", "RH", "U", "V", "HGT")):
            p_list.append(float(p))
            t_list.append(rec["T"])
            rh_list.append(rec["RH"])
            u_list.append(rec["U"])
            v_list.append(rec["V"])
            z_list.append(rec["HGT"])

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
        if v is None:
            return "N/A"
        f = float(v)
        if not np.isfinite(f):
            return "N/A"
        return fmt.format(f) + suffix
    except Exception:
        return "N/A"


def plot_skewt_meted(
    p, T, rh, u, v, z,
    location_name: str, grid_lat: float, grid_lon: float,
    ymd: str, run_hh: str, fhr: int, out_png: Path
):
    Td = dewpoint_from_relative_humidity(T, rh)
    u_kt = u.to("knots")
    v_kt = v.to("knots")
    wspd_kt = wind_speed(u_kt, v_kt)
    wdir_deg = wind_direction(u_kt, v_kt)

    # Wet-bulb temperature
    try:
        Tw = wet_bulb_temperature(p, T, Td)
    except Exception:
        Tw = None

    # Surface-based parcel
    sb_prof = parcel_profile(p, T[0], Td[0]).to("degC")
    sb_lcl_p, sb_lcl_t = lcl(p[0], T[0], Td[0])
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
        ml_p, ml_t, ml_td = mixed_layer_parcel(p, T, Td, depth=100 * units.hPa)
        ml_prof = parcel_profile(p, ml_t, ml_td).to("degC")
        ml_lcl_p, _ = lcl(ml_p, ml_t, ml_td)
        ml_lfc_p, _ = lfc(p, T, Td, ml_prof)
        ml_el_p, _ = el(p, T, Td, ml_prof)
        ml_cape, ml_cin = mixed_layer_cape_cin(p, T, Td, depth=100 * units.hPa)
    except Exception:
        ml_prof = None
        ml_lcl_p = ml_lfc_p = ml_el_p = np.nan * units.hPa
        ml_cape, ml_cin = np.nan * units("J/kg"), np.nan * units("J/kg")

    # Indices
    try:
        li_sb = float(lifted_index(p, T, sb_prof).to("delta_degC").m)
    except Exception:
        li_sb = np.nan
    try:
        li_ml = float(lifted_index(p, T, ml_prof).to("delta_degC").m) if ml_prof is not None else np.nan
    except Exception:
        li_ml = np.nan

    t850 = interp_at_p(p, T.to("degC").m, 850.0)
    td850 = interp_at_p(p, Td.to("degC").m, 850.0)
    t700 = interp_at_p(p, T.to("degC").m, 700.0)
    td700 = interp_at_p(p, Td.to("degC").m, 700.0)
    t500 = interp_at_p(p, T.to("degC").m, 500.0)

    k_index = (t850 - t500) + td850 - (t700 - td700) if all(np.isfinite([t850, t500, td850, t700, td700])) else np.nan
    total_totals = (t850 - t500) + (td850 - t500) if all(np.isfinite([t850, td850, t500])) else np.nan

    # SWEAT index
    try:
        u850 = interp_at_p(p, u_kt.m, 850.0)
        v850 = interp_at_p(p, v_kt.m, 850.0)
        u500 = interp_at_p(p, u_kt.m, 500.0)
        v500 = interp_at_p(p, v_kt.m, 500.0)
        f8 = math.hypot(u850, v850)
        f5 = math.hypot(u500, v500)
        d8 = (math.degrees(math.atan2(-u850, -v850)) + 360.0) % 360.0
        d5 = (math.degrees(math.atan2(-u500, -v500)) + 360.0) % 360.0
        s_term = 0.0
        if 130 <= d8 <= 250 and 210 <= d5 <= 310 and (d5 - d8) > 0 and f8 >= 15 and f5 >= 15:
            s_term = 125.0 * (math.sin(math.radians(d5 - d8)) + 0.2)
        sweat = 12.0 * max(td850, 0.0) + 20.0 * max(total_totals - 49.0, 0.0) + 2.0 * f8 + f5 + s_term
    except Exception:
        sweat = np.nan

    # 0-6 km Bulk Shear & BRN
    try:
        z_agl = (z - z[0]).to("meter")
        su, sv = bulk_shear(p, u, v, height=z_agl, depth=6000 * units.meter)
        shear6_ms = float(np.hypot(su.to("m/s").m, sv.to("m/s").m))
        shear6_kt = float(np.hypot(su.to("knots").m, sv.to("knots").m))
        brn_shear = 0.5 * (shear6_ms ** 2)
        brn = float(sb_cape.to("J/kg").m) / brn_shear if brn_shear > 0.5 else np.nan
    except Exception:
        shear6_kt = brn_shear = brn = np.nan

    # Thickness 1000-500 hPa
    z1000 = interp_at_p(p, z.to("meter").m, 1000.0)
    z500 = interp_at_p(p, z.to("meter").m, 500.0)
    thickness = (z500 - z1000) if np.isfinite(z1000) and np.isfinite(z500) else np.nan

    # Freezing level & Wet-bulb 0 level
    frz_p = find_zero_level(p, T)
    wb0_p = find_zero_level(p, Tw) if Tw is not None else np.nan

    # Precipitable water & surface moisture
    try:
        pwat_mm = float(precipitable_water(p, Td).to("mm").m)
    except Exception:
        pwat_mm = np.nan

    mr0 = float(mixing_ratio_from_relative_humidity(p[0], T[0], rh[0]).to("g/kg").m)
    sh0 = float(specific_humidity_from_mixing_ratio(mr0 * units("g/kg")).to("g/kg").m)
    vp0 = float(vapor_pressure(p[0], mr0 * units("g/kg")).to("hPa").m)
    theta0 = float(potential_temperature(p[0], T[0]).to("K").m)
    thetae0 = float(equivalent_potential_temperature(p[0], T[0], Td[0]).to("K").m)

    # --- FIGURE LAYOUT (MetEd Skew-T Style) ---
    fig = plt.figure(figsize=(13.5, 9.6), dpi=120, facecolor="white")
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[2.15, 1.0],
        height_ratios=[1.0, 1.95],
        left=0.055, right=0.985, top=0.935, bottom=0.06,
        wspace=0.08, hspace=0.08,
    )

    # Title bar
    valid_dt = datetime.strptime(f"{ymd}{run_hh}", "%Y%m%d%H") + timedelta(hours=fhr)
    loc_label = f"{location_name} ({grid_lat:.2f}°, {grid_lon:.2f}°)" if location_name else f"Point ({grid_lat:.2f}°, {grid_lon:.2f}°)"
    fig.text(
        0.055, 0.962,
        f"wxmaps.net | Skew-T Log-P Sounding — {loc_label}",
        fontsize=13, fontweight="bold", color="#0f2a47",
    )
    fig.text(
        0.985, 0.962,
        f"GFS 0.25° {ymd} {run_hh}Z +{fhr:03d}h | Valid: {valid_dt.strftime('%Y-%m-%d %H:%M')} UTC",
        fontsize=10.5, color="#334155", ha="right",
    )

    # 1) SKEW-T (Left spanning both rows)
    skew = SkewT(fig, rotation=45, subplot=gs[:, 0])
    skew.ax.set_facecolor("white")
    skew.plot(p, T, color="#dc2626", linewidth=2.6, label="Temperature")
    skew.plot(p, Td, color="#15803d", linewidth=2.6, label="Dewpoint")
    if Tw is not None:
        skew.plot(p, Tw, color="#2563eb", linewidth=1.6, label="Wet-Bulb")
    skew.plot(p, sb_prof, color="#6b7280", linewidth=2.0, linestyle="-", label="SB Parcel")
    if ml_prof is not None:
        skew.plot(p, ml_prof, color="#6b7280", linewidth=1.7, linestyle="--", label="ML Parcel")

    # Background reference lines (MetEd colors)
    skew.plot_dry_adiabats(t0=np.arange(-40, 200, 10) * units.degC, color="#f5c96b", alpha=0.65, linewidth=0.9)
    skew.plot_moist_adiabats(t0=np.arange(-10, 45, 5) * units.degC, color="#7dd3fc", alpha=0.65, linewidth=0.9, linestyle="--")
    skew.plot_mixing_lines(pressure=np.linspace(1000, 300, 20) * units.hPa, color="#86efac", alpha=0.7, linewidth=0.9, linestyle="--")

    # Wind barbs on the right edge
    skew.plot_barbs(p, u_kt, v_kt, xloc=1.02, length=6.0, linewidth=0.8, color="#1e293b")

    # Axis limits & styling
    skew.ax.set_ylim(1050, 100)
    skew.ax.set_xlim(-45, 50)
    skew.ax.set_yticks([1000, 925, 850, 700, 600, 500, 400, 300, 200, 100])
    skew.ax.set_yticklabels(["1000", "925", "850", "700", "600", "500", "400", "300", "200", "100"], fontsize=9, fontweight="bold")
    skew.ax.set_ylabel("Pressure (hPa)", fontsize=9.5, fontweight="bold", color="#0f2a47")
    skew.ax.set_xlabel("Temperature (°C)", fontsize=9.5, fontweight="bold", color="#0f2a47")
    skew.ax.grid(True, which="major", color="#cbd5e1", linewidth=0.6)

    # Level markers inside Skew-T right side
    def add_lvl_marker(p_val, label, color="#1e293b"):
        try:
            pv = float(p_val.to("hPa").m) if hasattr(p_val, "to") else float(p_val)
            if np.isfinite(pv) and 110 <= pv <= 1020:
                skew.ax.annotate(
                    f"{pv:.0f} mb {label} —",
                    xy=(0.97, pv), xycoords=("axes fraction", "data"),
                    ha="right", va="center", fontsize=7.8, fontweight="bold", color=color,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.75),
                )
        except Exception:
            pass

    add_lvl_marker(sb_lcl_p, "(LCL)", "#0f172a")
    add_lvl_marker(sb_lfc_p, "(LFC)", "#0f172a")
    add_lvl_marker(sb_el_p, "(EL)", "#0f172a")
    add_lvl_marker(frz_p, "(0°C)", "#0284c7")
    add_lvl_marker(wb0_p, "(WB 0°)", "#1d4ed8")

    # 2) HODOGRAPH (Top Right)
    ax_hod = fig.add_subplot(gs[0, 1])
    h = Hodograph(ax_hod, component_range=75)
    h.add_grid(increment=20, color="#cbd5e1", linewidth=0.8)
    h.plot(u_kt, v_kt, color="#64748b", linewidth=1.6)
    # Highlight 1, 3, 6 km dots
    z_agl_m = (z - z[0]).to("meter").m
    for km, col in [(1000, "#2563eb"), (3000, "#16a34a"), (6000, "#f59e0b")]:
        idx = int(np.argmin(np.abs(z_agl_m - km)))
        ax_hod.scatter(u_kt.m[idx], v_kt.m[idx], color=col, s=28, zorder=5, edgecolors="#0f172a", linewidths=0.7)
    ax_hod.set_title("Hodograph (kt)  [Blue: 1km, Green: 3km, Orange: 6km]", fontsize=8.5, fontweight="bold", color="#0f2a47", pad=4)
    ax_hod.tick_params(labelsize=7.5)

    # 3) INDICES TABLE (Bottom Right — MetEd Style)
    ax_tbl = fig.add_subplot(gs[1, 1])
    ax_tbl.axis("off")

    rows = [
        ("EL", fmt_val(sb_el_p.to("hPa").m if hasattr(sb_el_p, "to") else sb_el_p, "{:.0f}", " mb")),
        ("EL (mixed)", fmt_val(ml_el_p.to("hPa").m if hasattr(ml_el_p, "to") else ml_el_p, "{:.0f}", " mb")),
        ("LFC", fmt_val(sb_lfc_p.to("hPa").m if hasattr(sb_lfc_p, "to") else sb_lfc_p, "{:.0f}", " mb")),
        ("LFC (mixed)", fmt_val(ml_lfc_p.to("hPa").m if hasattr(ml_lfc_p, "to") else ml_lfc_p, "{:.0f}", " mb")),
        ("LCL", fmt_val(sb_lcl_p.to("hPa").m if hasattr(sb_lcl_p, "to") else sb_lcl_p, "{:.0f}", " mb")),
        ("LCL (mixed)", fmt_val(ml_lcl_p.to("hPa").m if hasattr(ml_lcl_p, "to") else ml_lcl_p, "{:.0f}", " mb")),
        ("SBCAPE", fmt_val(sb_cape.to("J/kg").m, "{:.0f}", " J/kg")),
        ("MLCAPE", fmt_val(ml_cape.to("J/kg").m if hasattr(ml_cape, "to") else ml_cape, "{:.0f}", " J/kg")),
        ("CIN", fmt_val(sb_cin.to("J/kg").m, "{:.0f}", " J/kg")),
        ("MLCIN", fmt_val(ml_cin.to("J/kg").m if hasattr(ml_cin, "to") else ml_cin, "{:.0f}", " J/kg")),
        ("Bulk Richardson Num.", fmt_val(brn, "{:.0f}")),
        ("BRN Shear", fmt_val(brn_shear, "{:.0f}", " m²/s²")),
        ("Shear 0–6 km", fmt_val(shear6_kt, "{:.0f}", " kt")),
        ("Lifted Index", fmt_val(li_sb, "{:.1f}")),
        ("Lifted Index (mixed)", fmt_val(li_ml, "{:.1f}")),
        ("K Index", fmt_val(k_index, "{:.0f}")),
        ("Total Totals", fmt_val(total_totals, "{:.0f}")),
        ("SWEAT", fmt_val(sweat, "{:.0f}")),
        ("Thickness (1000-500)", fmt_val(thickness, "{:.0f}", " m")),
        ("Wet-Bulb 0°", fmt_val(wb0_p, "{:.0f}", " mb")),
        ("Freezing Lvl", fmt_val(frz_p, "{:.0f}", " mb")),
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
    table.set_fontsize(8.0)
    table.scale(1.0, 1.04)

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

    fig.savefig(out_png, dpi=120, facecolor="white")
    plt.close(fig)

    return {
        "SBCAPE": fmt_val(sb_cape.to("J/kg").m, "{:.0f}", " J/kg"),
        "MLCAPE": fmt_val(ml_cape.to("J/kg").m if hasattr(ml_cape, "to") else ml_cape, "{:.0f}", " J/kg"),
        "LCL": fmt_val(sb_lcl_p.to("hPa").m if hasattr(sb_lcl_p, "to") else sb_lcl_p, "{:.0f}", " hPa"),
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
        p, T, rh, u, v, z, glat, glon = extract_profile_from_grib(grib_path, lat, lon)
        dst_png = out_dir / f"{job_id}.png"
        summary = plot_skewt_meted(p, T, rh, u, v, z, loc_name, glat, glon, ymd, run_hh, fhr, dst_png)
        meta["status"] = "ok"
        meta["image"] = f"output/{job_id}.png"
        meta["summary"] = summary
    except Exception as exc:
        meta["error"] = str(exc)

    (out_dir / f"{job_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {job_id} status={meta['status']}")


if __name__ == "__main__":
    main()
