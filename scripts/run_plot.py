import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import eccodes
import numpy as np
from netCDF4 import Dataset, num2date

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synoptic_presets import expand_synoptic_directive

DATA_SOURCE_BASE = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
CPC_DODSC_BASE = "https://psl.noaa.gov/thredds/dodsC/Datasets/cpc_global_temp"
CPC_NCSS_BASE = "https://psl.noaa.gov/thredds/ncss/grid/Datasets/cpc_global_temp"

LEVEL_SHORT_TO_SOURCE = {
    "sfc": "surface",
    "msl": "mean_sea_level",
    "2m": "2_m_above_ground",
    "10m": "10_m_above_ground",
    "80m": "80_m_above_ground",
    "100m": "100_m_above_ground",
    "eatm": "entire_atmosphere",
    "clm": r"entire_atmosphere_\(considered_as_a_single_layer\)",
    "trop": "tropopause",
    "maxw": "max_wind",
    "0c": "0C_isotherm",
    "pbl": "planetary_boundary_layer",
    "lcld": "low_cloud_layer",
    "mcld": "middle_cloud_layer",
    "hcld": "high_cloud_layer",
    "ml180": "180-0_mb_above_ground",
    "ml90": "90-0_mb_above_ground",
    "ml255": "255-0_mb_above_ground",
    "srh3k": "3000-0_m_above_ground",
    "srh1k": "1000-0_m_above_ground",
    "stm6k": "6000-0_m_above_ground",
    "soil1": "0-0.1_m_below_ground",
    "soil2": "0.1-0.4_m_below_ground",
    "soil3": "0.4-1_m_below_ground",
    "soil4": "1-2_m_below_ground",
}

SOURCE_TO_SHORT = {v: k for k, v in LEVEL_SHORT_TO_SOURCE.items()}
SOURCE_TO_SHORT["entire_atmosphere_(considered_as_a_single_layer)"] = "clm"

SHORT_LEVEL_REGEX = "|".join(
    sorted(LEVEL_SHORT_TO_SOURCE.keys(), key=len, reverse=True)
)

FORBIDDEN_PATTERNS = [
    r"^\s*['\"]?\s*!",
    r"\bwrite\s*\(",
    r"\bread\s*\(",
    r"\bopen\b",
    r"\bsdfopen\b",
    r"\bxdfopen\b",
    r"\bfwrite\b",
    r"\bgxprint\b",
    r"\bprintim\b",
    r"\benable\s+print\b",
    r"\bquit\b",
    r"\breturn\b",
    r"\breinit\b",
    r"`",
    r";\s*!",
]

VAR_BASE_UNITS = {
    "TMP": "K",
    "DPT": "K",
    "TMAX": "K",
    "TMIN": "K",
    "TSOIL": "K",
    "APTMP": "K",
    "POT": "K",
    "PRMSL": "Pa",
    "MSLET": "Pa",
    "PRES": "Pa",
    "HGT": "gpm",
    "RH": "%",
    "SPFH": "kg/kg",
    "VVEL": "Pa/s",
    "UGRD": "m/s",
    "VGRD": "m/s",
    "GUST": "m/s",
    "APCP": "mm",
    "ACPCP": "mm",
    "NCPCP": "mm",
    "PWAT": "mm",
    "WEASD": "mm",
    "PRATE": "mm/s",
    "CAPE": "J/kg",
    "CIN": "J/kg",
    "TCDC": "%",
    "LCDC": "%",
    "MCDC": "%",
    "HCDC": "%",
    "HPBL": "m",
    "VIS": "m",
    "SNOD": "m",
    "ABSV": "1/s",
    "HLCY": "m2/s2",
    "REFC": "dBZ",
    "REFD": "dBZ",
    "LFTX": "K",
    "4LFTX": "K",
    "DSWRF": "W/m2",
    "DLWRF": "W/m2",
    "USWRF": "W/m2",
    "ULWRF": "W/m2",
    "SHTFL": "W/m2",
    "LHTFL": "W/m2",
}

CBARN_GS = """function main(args)
unit = args
'q shades'
shdinfo = result
if (subwrd(shdinfo,1)='None')
  return
endif
'q gxinfo'
rec3 = sublin(result,3)
rec4 = sublin(result,4)
xmin = subwrd(rec3,4)
xmax = subwrd(rec3,6)
ymin = subwrd(rec4,4)

line1 = sublin(shdinfo,1)
cnum = subwrd(line1,5)
if (cnum < 2)
  return
endif
bar_max = xmax
if (unit != '')
  bar_max = xmax - 0.85
endif
xwid = (bar_max - xmin) / cnum
ybot = ymin - 0.66
if (ybot < 0.50)
  ybot = 0.50
endif
ytop = ybot + 0.21
ylbl = ybot - 0.06

i = 1
while (i <= cnum)
  rec = sublin(shdinfo, i + 1)
  col = subwrd(rec, 1)
  hi  = subwrd(rec, 3)
  x1 = xmin + (i - 1) * xwid
  x2 = x1 + xwid
  'set line 'col
  'draw recf 'x1' 'ybot' 'x2' 'ytop
  'set line 1 1 2'
  'draw rec 'x1' 'ybot' 'x2' 'ytop
  if (i < cnum)
    'set string 1 tc 3 0'
    'set strsiz 0.10 0.11'
    'draw string 'x2' 'ylbl' 'hi
  endif
  i = i + 1
endwhile
if (unit != '')
  ux = bar_max + 0.08
  uy = (ybot + ytop) / 2
  'set string 1 l 5 0'
  'set strsiz 0.10 0.11'
  'draw string 'ux' 'uy' ['unit']'
endif
return
"""


def source_level_from_any(level: str) -> str:
    lvl = level.strip()
    if lvl in LEVEL_SHORT_TO_SOURCE:
        return LEVEL_SHORT_TO_SOURCE[lvl]
    if lvl == "entire_atmosphere_(considered_as_a_single_layer)":
        return LEVEL_SHORT_TO_SOURCE["clm"]
    m = re.fullmatch(r"(\d+)mb", lvl, re.IGNORECASE)
    if m:
        return f"{m.group(1)}_mb"
    return lvl


def short_level_from_source(level: str) -> str:
    lvl = level.strip()
    if lvl in SOURCE_TO_SHORT:
        return SOURCE_TO_SHORT[lvl]
    if lvl in LEVEL_SHORT_TO_SOURCE:
        return lvl
    m = re.fullmatch(r"(\d+)_mb", lvl, re.IGNORECASE)
    if m:
        return f"{m.group(1)}mb"
    return re.sub(r"[^A-Za-z0-9]", "", lvl)[:8]


def grads_var_name(var: str, level: str) -> str:
    clean_var = re.sub(r"[^A-Za-z0-9]", "", var).upper()
    if clean_var and clean_var[0].isdigit():
        clean_var = "V" + clean_var
    short_lvl = short_level_from_source(level)
    return f"{clean_var}_{short_lvl}"


def resolve_latest_run(date_str: str, run_str: str):
    if date_str and date_str.lower() not in ("auto", "latest"):
        run_clean = str(run_str or "00").zfill(2)
        return date_str.replace("-", ""), run_clean
    ref = datetime.now(timezone.utc) - timedelta(hours=5)
    cycle = (ref.hour // 6) * 6
    return ref.strftime("%Y%m%d"), f"{cycle:02d}"


def normalize_hour(hour_val) -> int:
    h = int(hour_val)
    h = max(0, min(384, h))
    if h > 120:
        h = round(h / 3) * 3
    return h


def sanitize_user_script(script: str) -> str:
    if len(script) > 120000:
        raise ValueError("Custom script is too long (max 120000 chars).")
    for idx, line in enumerate(script.splitlines(), start=1):
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, line, re.IGNORECASE):
                raise ValueError(f"Blocked unsafe command on line {idx}: {line.strip()}")
    return script


def extract_vars_from_script(script: str):
    found = set()
    pattern = rf"\b([A-Z][A-Z0-9]{{1,8}})_([0-9]+mb|{SHORT_LEVEL_REGEX})\b"
    for match in re.finditer(pattern, script):
        var_name = match.group(1)
        if var_name.startswith("V") and len(var_name) > 1 and var_name[1].isdigit():
            var_name = var_name[1:]
        lvl_src = source_level_from_any(match.group(2))
        found.add((var_name, lvl_src))
    return found


def extract_domain_from_script(script: str, default_domain: dict) -> dict:
    d = dict(default_domain)
    m_lat = re.search(r"['\"]?\s*set\s+lat\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", script, re.IGNORECASE)
    m_lon = re.search(r"['\"]?\s*set\s+lon\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", script, re.IGNORECASE)
    if m_lat:
        a, b = float(m_lat.group(1)), float(m_lat.group(2))
        if a < b:
            d["lat_min"], d["lat_max"] = max(-90.0, a), min(90.0, b)
    if m_lon:
        a, b = float(m_lon.group(1)), float(m_lon.group(2))
        if a < b:
            d["lon_min"], d["lon_max"] = max(-180.0, a), min(360.0, b)
    return d


def parse_compare_directive(script: str):
    m = re.search(r"^\s*\*\s*@COMPARE_RUNS\b(.*)$", script, re.IGNORECASE | re.MULTILINE)
    if not m:
        return None
    opts = dict(re.findall(r"(\w+)=([A-Za-z0-9_,.-]+)", m.group(1)))
    valid_cycles = {"00", "06", "12", "18"}
    runs = []
    for r in opts.get("runs", "00,06,12,18").split(","):
        rc = r.strip().zfill(2)
        if rc in valid_cycles and rc not in runs:
            runs.append(rc)
    if not runs:
        runs = ["00", "06", "12", "18"]
    step = max(3, min(24, int(opts.get("step", "6"))))
    maxh = max(6, min(384, int(opts.get("maxh", "240"))))
    date_mode = opts.get("date", "yesterday").lower()
    return {"runs": runs, "step": step, "maxh": maxh, "date_mode": date_mode}


def extract_compare_base_vars(script: str, runs: list):
    run_pat = "|".join(re.escape(r) for r in runs)
    pattern = rf"\b([A-Z][A-Z0-9]{{1,8}})_([0-9]+mb|{SHORT_LEVEL_REGEX})_({run_pat})\b"
    found = set()
    for m in re.finditer(pattern, script):
        var_name = m.group(1)
        if var_name.startswith("V") and len(var_name) > 1 and var_name[1].isdigit():
            var_name = var_name[1:]
        short_lvl = m.group(2)
        nomads_lev = source_level_from_any(short_lvl)
        found.add((var_name, short_lvl, nomads_lev))
    if not found:
        found.add(("TMP", "2m", "2_m_above_ground"))
    if len(found) > 2:
        raise ValueError("Multi-run comparison supports at most 2 variables at a time.")
    return sorted(found)


def parse_climate_directive(script: str):
    m = re.search(r"^\s*\*\s*@CLIMATE_ANOM\b(.*)$", script, re.IGNORECASE | re.MULTILINE)
    if not m:
        return None
    opts = dict(re.findall(r"(\w+)=([A-Za-z0-9_,.-]+)", m.group(1)))
    days = max(7, min(90, int(opts.get("days", "30"))))
    month_str = opts.get("month", "").strip()
    if month_str and not re.fullmatch(r"\d{4}-\d{2}", month_str):
        month_str = ""
    return {"days": days, "month": month_str}


def _fetch_cpc_subset(fname: str, var_name: str, lat_lo: float, lat_hi: float, lon_lo: float, lon_hi: float, work_dir: Path):
    def _clean_var(ds, vname):
        if vname in ds.variables:
            return ds.variables[vname]
        skip = {"lat", "lon", "time", "latitude", "longitude", "climatology_bounds", "valid_yr_count"}
        for k in ds.variables:
            if k not in skip:
                return ds.variables[k]
        raise RuntimeError(f"Variable {vname} not found in {fname}")

    def _to_celsius(arr, vobj):
        arr = np.ma.filled(np.ma.masked_invalid(arr), np.nan).astype(np.float32)
        arr[(arr < -120.0) | (arr > 120.0)] = np.nan
        units = str(getattr(vobj, "units", "")).lower()
        if "k" in units and "c" not in units:
            arr = arr - 273.15
        return arr

    try:
        with Dataset(f"{CPC_DODSC_BASE}/{fname}", "r") as ds:
            lats = np.array(ds.variables["lat"][:], dtype=np.float64)
            lons_raw = np.array(ds.variables["lon"][:], dtype=np.float64)
            tvar = ds.variables["time"]
            t_dates = [
                datetime(d.year, d.month, d.day).date()
                for d in num2date(tvar[:], tvar.units, getattr(tvar, "calendar", "standard"))
            ]
            lat_idx = np.where((lats >= lat_lo) & (lats <= lat_hi))[0]
            if len(lat_idx) == 0:
                raise RuntimeError("No latitude grid points in requested domain.")
            i0, i1 = int(lat_idx[0]), int(lat_idx[-1]) + 1
            sub_lats = lats[i0:i1]
            vobj = _clean_var(ds, var_name)

            if lon_lo < 0 and lon_hi > 0:
                w_idx = np.where(lons_raw >= (lon_lo % 360.0))[0]
                e_idx = np.where(lons_raw <= (lon_hi % 360.0))[0]
                parts, lon_parts = [], []
                if len(w_idx):
                    parts.append(_to_celsius(vobj[:, i0:i1, int(w_idx[0]):int(w_idx[-1]) + 1], vobj))
                    lon_parts.append(lons_raw[int(w_idx[0]):int(w_idx[-1]) + 1] - 360.0)
                if len(e_idx):
                    parts.append(_to_celsius(vobj[:, i0:i1, int(e_idx[0]):int(e_idx[-1]) + 1], vobj))
                    lon_parts.append(lons_raw[int(e_idx[0]):int(e_idx[-1]) + 1])
                arr = np.concatenate(parts, axis=2)
                sub_lons = np.concatenate(lon_parts)
            else:
                if lon_lo < 0:
                    j_idx = np.where((lons_raw >= (lon_lo % 360.0)) & (lons_raw <= (lon_hi % 360.0)))[0]
                    sub_lons = lons_raw[int(j_idx[0]):int(j_idx[-1]) + 1] - 360.0
                else:
                    j_idx = np.where((lons_raw >= lon_lo) & (lons_raw <= lon_hi))[0]
                    sub_lons = lons_raw[int(j_idx[0]):int(j_idx[-1]) + 1]
                arr = _to_celsius(vobj[:, i0:i1, int(j_idx[0]):int(j_idx[-1]) + 1], vobj)

            return t_dates, sub_lats, sub_lons, arr, int(arr.size * 4)
    except Exception:
        pass

    last_err = None
    for t_key in ("time", "temporal"):
        params = urllib.parse.urlencode([
            ("var", var_name),
            ("north", f"{lat_hi:.2f}"),
            ("south", f"{lat_lo:.2f}"),
            ("west", f"{lon_lo:.2f}"),
            ("east", f"{lon_hi:.2f}"),
            ("horizStride", "1"),
            (t_key, "all"),
            ("accept", "netcdf"),
        ])
        url = f"{CPC_NCSS_BASE}/{fname}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "wxmaps.net/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            tmp_nc = work_dir / f"cpc_{fname}"
            tmp_nc.write_bytes(raw)
            try:
                with Dataset(tmp_nc, "r") as ds:
                    lat_k = "lat" if "lat" in ds.variables else "latitude"
                    lon_k = "lon" if "lon" in ds.variables else "longitude"
                    sub_lats = np.array(ds.variables[lat_k][:], dtype=np.float64)
                    sub_lons = np.array(ds.variables[lon_k][:], dtype=np.float64)
                    if lon_lo < 0 and np.any(sub_lons > 180.0):
                        sub_lons = np.where(sub_lons > 180.0, sub_lons - 360.0, sub_lons)
                    tvar = ds.variables["time"]
                    t_dates = [
                        datetime(d.year, d.month, d.day).date()
                        for d in num2date(tvar[:], tvar.units, getattr(tvar, "calendar", "standard"))
                    ]
                    vobj = _clean_var(ds, var_name)
                    arr = _to_celsius(vobj[:], vobj)
            finally:
                if tmp_nc.exists():
                    tmp_nc.unlink()
            if arr.shape[0] > 1:
                return t_dates, sub_lats, sub_lons, arr, len(raw)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not fetch CPC climate dataset {fname}: {last_err}")


def build_climate_anomaly_dataset(clim_cfg: dict, domain: dict, work_dir: Path):
    t_start = time.perf_counter()
    lat_lo = max(-89.75, domain["lat_min"] - 1.5)
    lat_hi = min(89.75, domain["lat_max"] + 1.5)
    lon_lo = max(-180.0, domain["lon_min"] - 1.5)
    lon_hi = min(360.0, domain["lon_max"] + 1.5)

    today = datetime.now(timezone.utc).date()
    if clim_cfg["month"]:
        years = [int(clim_cfg["month"][:4])]
    else:
        years = [today.year]
        if today.timetuple().tm_yday <= clim_cfg["days"] + 5:
            years = [today.year - 1, today.year]

    jobs = [
        ("tmax_ltm", "tmax.day.ltm.1991-2020.nc", "tmax"),
        ("tmin_ltm", "tmin.day.ltm.1991-2020.nc", "tmin"),
    ]
    for yr in years:
        jobs.append((f"tmax_{yr}", f"tmax.{yr}.nc", "tmax"))
        jobs.append((f"tmin_{yr}", f"tmin.{yr}.nc", "tmin"))

    def _run_job(j):
        key, fn, vn = j
        return key, _fetch_cpc_subset(fn, vn, lat_lo, lat_hi, lon_lo, lon_hi, work_dir)

    fetched = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for k, res in ex.map(_run_job, jobs):
            fetched[k] = res

    total_bytes = sum(v[4] for v in fetched.values())
    _, lats_raw, lons_raw, tmax_ltm, _ = fetched["tmax_ltm"]
    _, _, _, tmin_ltm, _ = fetched["tmin_ltm"]

    obs_tmax, obs_tmin = {}, {}
    for yr in years:
        dt_x, _, _, ax, _ = fetched[f"tmax_{yr}"]
        dt_n, _, _, an, _ = fetched[f"tmin_{yr}"]
        for idx, d in enumerate(dt_x):
            obs_tmax[d] = ax[idx]
        for idx, d in enumerate(dt_n):
            obs_tmin[d] = an[idx]

    common_dates = sorted(set(obs_tmax.keys()) & set(obs_tmin.keys()))
    if clim_cfg["month"]:
        ty, tm = int(clim_cfg["month"][:4]), int(clim_cfg["month"][5:7])
        selected = [d for d in common_dates if d.year == ty and d.month == tm]
    else:
        selected = common_dates[-clim_cfg["days"]:]

    if not selected:
        raise RuntimeError("No CPC daily temperature observations found for the requested period.")

    lat_ord = np.argsort(lats_raw)
    lon_ord = np.argsort(lons_raw)
    lats_s = lats_raw[lat_ord].astype(np.float32)
    lons_s = lons_raw[lon_ord].astype(np.float32)

    nt, nj, ni = len(selected), len(lats_s), len(lons_s)
    tmean_c = np.full((nt, nj, ni), np.nan, dtype=np.float32)
    tclim_c = np.full((nt, nj, ni), np.nan, dtype=np.float32)
    tanom_c = np.full((nt, nj, ni), np.nan, dtype=np.float32)

    for i, d in enumerate(selected):
        d_noleap = datetime(2001, d.month, 28 if (d.month == 2 and d.day == 29) else d.day).date()
        doy_idx = (d_noleap - datetime(2001, 1, 1).date()).days
        tx = obs_tmax[d][np.ix_(lat_ord, lon_ord)]
        tn = obs_tmin[d][np.ix_(lat_ord, lon_ord)]
        cx = tmax_ltm[doy_idx][np.ix_(lat_ord, lon_ord)]
        cn = tmin_ltm[doy_idx][np.ix_(lat_ord, lon_ord)]
        tm_day = 0.5 * (tx + tn)
        cl_day = 0.5 * (cx + cn)
        tmean_c[i] = tm_day
        tclim_c[i] = cl_day
        tanom_c[i] = tm_day - cl_day

    in_lat = (lats_s >= domain["lat_min"]) & (lats_s <= domain["lat_max"])
    in_lon = (lons_s >= domain["lon_min"]) & (lons_s <= domain["lon_max"])
    w2d = np.cos(np.deg2rad(lats_s[in_lat]))[:, None] * np.ones((1, int(np.sum(in_lon))), dtype=np.float32)

    daily_anom, daily_tmean, daily_tclim = [], [], []
    for i in range(nt):
        sa = tanom_c[i][np.ix_(in_lat, in_lon)]
        st = tmean_c[i][np.ix_(in_lat, in_lon)]
        sc = tclim_c[i][np.ix_(in_lat, in_lon)]
        valid = np.isfinite(sa) & np.isfinite(st) & np.isfinite(sc)
        if np.any(valid):
            ws = float(np.sum(w2d[valid]))
            daily_anom.append(float(np.sum(sa[valid] * w2d[valid]) / ws))
            daily_tmean.append(float(np.sum(st[valid] * w2d[valid]) / ws))
            daily_tclim.append(float(np.sum(sc[valid] * w2d[valid]) / ws))

    anom_mean = float(np.mean(daily_anom)) if daily_anom else 0.0
    a_lo = int(np.floor(min(-2.0, (min(daily_anom) if daily_anom else -2.0) - 1.0)))
    a_hi = int(np.ceil(max(2.0, (max(daily_anom) if daily_anom else 2.0) + 1.0)))
    tm_lo = int(np.floor(min((daily_tmean + daily_tclim) or [-5.0]) - 2.0))
    tm_hi = int(np.ceil(max((daily_tmean + daily_tclim) or [15.0]) + 2.0))

    out_nc = work_dir / "data.nc"
    with Dataset(out_nc, "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("time", nt)
        ds.createDimension("lat", nj)
        ds.createDimension("lon", ni)

        vt = ds.createVariable("time", "f8", ("time",))
        vt.units = f"days since {selected[0].strftime('%Y-%m-%d')} 00:00:00"
        vt.calendar = "standard"
        vt[:] = [(d - selected[0]).days for d in selected]

        vla = ds.createVariable("lat", "f4", ("lat",))
        vla.units = "degrees_north"
        vla.axis = "Y"
        vla[:] = lats_s

        vlo = ds.createVariable("lon", "f4", ("lon",))
        vlo.units = "degrees_east"
        vlo.axis = "X"
        vlo[:] = lons_s

        for name, cube in (("TANOM", tanom_c), ("TMEAN", tmean_c), ("TCLIM", tclim_c)):
            nv = ds.createVariable(name, "f4", ("time", "lat", "lon"), fill_value=-9999.0)
            nv.missing_value = np.float32(-9999.0)
            nv[:] = np.where(np.isfinite(cube), cube, -9999.0).astype(np.float32)

    dl_sec = round(time.perf_counter() - t_start, 2)
    dl_mb = round(total_bytes / (1024 * 1024), 2)
    return out_nc, {
        "t_count": nt,
        "anom_start": selected[0].strftime("%Y-%m-%d"),
        "anom_end": selected[-1].strftime("%Y-%m-%d"),
        "anom_mean": f"{anom_mean:+.2f}",
        "a_lo": a_lo,
        "a_hi": a_hi,
        "tm_lo": tm_lo,
        "tm_hi": tm_hi,
        "dl_sec": dl_sec,
        "dl_mb": dl_mb,
    }


def build_data_url(date_ymd: str, run_hh: str, fhour: int, var: str, level: str, domain: dict) -> str:
    fstr = f"{fhour:03d}"
    params = [
        ("file", f"gfs.t{run_hh}z.pgrb2.0p25.f{fstr}"),
        (f"var_{var}", "on"),
        (f"lev_{level}", "on"),
        ("subr
