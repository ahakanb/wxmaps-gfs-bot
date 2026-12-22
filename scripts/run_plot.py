import json
import os
import re
import shutil
import subprocess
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

ACCUM_PRECIP_VARS = {"APCP", "ACPCP", "NCPCP"}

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
    "WIND": "m/s",
    "WSPD": "m/s",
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
    "LFTX": "deg C",
    "4LFTX": "deg C",
    "DSWRF": "W/m2",
    "DLWRF": "W/m2",
    "USWRF": "W/m2",
    "ULWRF": "W/m2",
    "SHTFL": "W/m2",
    "LHTFL": "W/m2",
}

# Professional horizontal colorbar with triangular open ends & smart anti-overlap label stride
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

bar_min = xmin
bar_max = xmax
if (unit != '')
  bar_max = xmax - 0.95
endif

ybot = ymin - 0.66
if (ybot < 0.52)
  ybot = 0.52
endif
ytop = ybot + 0.21
ymid = (ybot + ytop) / 2
ylbl = ybot - 0.06

xwid = (bar_max - bar_min) / cnum

* Anti-overlap label stride & font sizing
stride = 1
fsx = 0.095
fsy = 0.105
if (cnum > 12)
  fsx = 0.082
  fsy = 0.092
endif
if (cnum > 16)
  stride = 2
  fsx = 0.085
  fsy = 0.095
endif

i = 1
odd = 0
while (i <= cnum)
  rec = sublin(shdinfo, i + 1)
  col = subwrd(rec, 1)
  hi  = subwrd(rec, 3)
  x1 = bar_min + (i - 1) * xwid
  x2 = x1 + xwid

  if (i = 1 & cnum >= 3)
    'set line 'col
    'draw polyf 'x1' 'ymid' 'x2' 'ybot' 'x2' 'ytop
    'set line 1 1 2'
    'draw line 'x1' 'ymid' 'x2' 'ybot
    'draw line 'x2' 'ybot' 'x2' 'ytop
    'draw line 'x2' 'ytop' 'x1' 'ymid
  else
    if (i = cnum & cnum >= 3)
      'set line 'col
      'draw polyf 'x1' 'ybot' 'x2' 'ymid' 'x1' 'ytop
      'set line 1 1 2'
      'draw line 'x1' 'ybot' 'x2' 'ymid
      'draw line 'x2' 'ymid' 'x1' 'ytop
      'draw line 'x1' 'ytop' 'x1' 'ybot
    else
      'set line 'col
      'draw recf 'x1' 'ybot' 'x2' 'ytop
      'set line 1 1 2'
      'draw rec 'x1' 'ybot' 'x2' 'ytop
    endif
  endif

  if (i < cnum)
    odd = 1 - odd
    show_lbl = 1
    if (stride = 2 & odd = 0 & i != cnum - 1)
      show_lbl = 0
    endif
    if (show_lbl = 1)
      'set string 1 tc 3 0'
      'set strsiz 'fsx' 'fsy
      'draw string 'x2' 'ylbl' 'hi
    endif
  endif
  i = i + 1
endwhile

if (unit != '')
  ux = bar_max + 0.10
  'set string 1 l 5 0'
  'set strsiz 0.095 0.105'
  'draw string 'ux' 'ymid' ['unit']'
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
        if var_name in ("WIND", "WSPD"):
            found.add(("UGRD", lvl_src))
            found.add(("VGRD", lvl_src))
        else:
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
        ("subregion", ""),
        ("leftlon", str(domain["lon_min"])),
        ("rightlon", str(domain["lon_max"])),
        ("toplat", str(domain["lat_max"])),
        ("bottomlat", str(domain["lat_min"])),
        ("dir", f"/gfs.{date_ymd}/{run_hh}/atmos"),
    ]
    return f"{DATA_SOURCE_BASE}?{urllib.parse.urlencode(params)}"


def download_field(args):
    date_ymd, run_hh, fhour, var, level, domain, work_dir = args
    if (var.upper() in ACCUM_PRECIP_VARS or var.upper() == "PRATE") and fhour == 0:
        raise RuntimeError(
            f"GFS precipitation field ({var}) is not available at analysis hour +000h on NOAA NOMADS. "
            f"Please select forecast hour >= +001h (e.g. +003h or +006h)."
        )

    url = build_data_url(date_ymd, run_hh, fhour, var, level, domain)
    gname = grads_var_name(var, level)
    out_file = work_dir / f"{gname}.dat"
    req = urllib.request.Request(url, headers={"User-Agent": "wxmaps.net/1.0"})

    raw = None
    last_err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) >= 100 and data.startswith(b"GRIB"):
                raw = data
                break
            raise RuntimeError(
                f"Requested field is not available in NOAA NOMADS GFS run: "
                f"{var} at {short_level_from_source(level)} ({date_ymd} {run_hh}Z +{fhour:03d}h)."
            )
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(
                f"NOAA NOMADS returned HTTP {e.code} for {var} at {short_level_from_source(level)} "
                f"({date_ymd} {run_hh}Z +{fhour:03d}h)."
            )
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(
                f"NOAA NOMADS temporarily unavailable for {var} at {short_level_from_source(level)} "
                f"({date_ymd} {run_hh}Z +{fhour:03d}h): {last_err}"
            )

    out_file.write_bytes(raw)
    return gname, out_file


def _parse_grib_message(gid, req_lon_min: float):
    try:
        eccodes.codes_set(gid, "missingValue", -9999.0)
    except Exception:
        pass

    try:
        mv = float(eccodes.codes_get(gid, "missingValue"))
    except Exception:
        mv = -9999.0

    ni = int(eccodes.codes_get(gid, "Ni"))
    nj = int(eccodes.codes_get(gid, "Nj"))
    lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
    lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
    lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
    lon2 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
    vals = eccodes.codes_get_values(gid).astype(np.float32).reshape((nj, ni))

    # Safely mask missing values without clipping valid high values (e.g. PRMSL ~101325 Pa, HGT ~12000 gpm)
    bad = (~np.isfinite(vals)) | (np.abs(vals) > 1e15) | np.isclose(vals, mv, rtol=0.0, atol=1e-3)
    vals = np.where(bad, -9999.0, vals).astype(np.float32)

    if lat1 > lat2:
        vals = vals[::-1, :]
        lats = np.linspace(lat2, lat1, nj, dtype=np.float32)
    else:
        lats = np.linspace(lat1, lat2, nj, dtype=np.float32)

    if lon1 > lon2:
        lons = np.linspace(lon1 - 360.0, lon2, ni, dtype=np.float32)
    elif req_lon_min < 0 and lon1 > 180.0:
        lons = np.linspace(lon1 - 360.0, lon2 - 360.0, ni, dtype=np.float32)
    else:
        lons = np.linspace(lon1, lon2, ni, dtype=np.float32)

    def _safe_get(key, default=""):
        try:
            return eccodes.codes_get(gid, key)
        except Exception:
            return default

    raw_unit = str(_safe_get("units", "") or "").strip()
    raw_unit = raw_unit.replace("**-1", "/s").replace("**-2", "/m2").replace("m s/s", "m/s")
    step_type = str(_safe_get("stepType", "") or "").strip().lower()
    step_range = str(_safe_get("stepRange", "") or "").strip()

    span_h = None
    m_rng = re.fullmatch(r"(\d+)-(\d+)", step_range)
    if m_rng:
        span_h = int(m_rng.group(2)) - int(m_rng.group(1))
    else:
        try:
            s0 = int(_safe_get("startStep", 0))
            s1 = int(_safe_get("endStep", 0))
            if s1 > s0:
                span_h = s1 - s0
                step_range = f"{s0}-{s1}"
        except Exception:
            pass

    return {
        "lats": lats,
        "lons": lons,
        "vals": vals,
        "unit": raw_unit,
        "step_type": step_type,
        "step_range": step_range,
        "span_hours": span_h,
    }


def read_grid_file_with_meta(data_path: Path, req_lon_min: float, var_code: str = "", accum_mode: str = "bucket"):
    """
    Reads all GRIB2 messages in data_path and selects the meteorologically correct record.
    For GFS accumulated precipitation (APCP/ACPCP/NCPCP), NOMADS often includes both
    the 3h/6h interval bucket (e.g. 18-24) and the run-total accumulation (0-24).
    - accum_mode='bucket' (default): picks the shortest non-zero interval (3h or 6h bucket).
    - accum_mode='total': picks the longest accumulation interval (run total).
    """
    messages = []
    with open(data_path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                messages.append(_parse_grib_message(gid, req_lon_min))
            finally:
                eccodes.codes_release(gid)

    if not messages:
        raise RuntimeError(f"Data grid could not be read for {data_path.stem}.")

    chosen = messages[0]
    if len(messages) > 1 and var_code.upper() in ACCUM_PRECIP_VARS:
        with_span = [m for m in messages if m["span_hours"] and m["span_hours"] > 0]
        if with_span:
            if accum_mode == "total":
                chosen = max(with_span, key=lambda m: m["span_hours"])
            else:
                chosen = min(with_span, key=lambda m: m["span_hours"])

    return chosen["lats"], chosen["lons"], chosen["vals"], {
        "raw_unit": chosen["unit"],
        "step_type": chosen["step_type"],
        "step_range": chosen["step_range"],
        "span_hours": chosen["span_hours"],
        "num_messages": len(messages),
    }


def read_grid_file(data_path: Path, req_lon_min: float):
    lats, lons, vals, _ = read_grid_file_with_meta(data_path, req_lon_min)
    return lats, lons, vals


def get_standard_transform(var: str, gname: str, field_meta: dict | None = None):
    """
    Returns (grads_expr, display_unit, py_convert_fn) for standard operational meteorology units.
    """
    v = var.upper()
    fm = field_meta or {}

    if v in ("TMP", "DPT", "TMAX", "TMIN", "TSOIL", "APTMP"):
        return f"{gname} - 273.15", "deg C", lambda x: x - 273.15
    if v in ("PRMSL", "MSLET", "PRES"):
        return f"{gname} / 100.0", "hPa", lambda x: x / 100.0
    if v == "PRATE":
        return f"{gname} * 3600.0", "mm/h", lambda x: x * 3600.0
    if v == "SPFH":
        return f"{gname} * 1000.0", "g/kg", lambda x: x * 1000.0
    if v == "ABSV":
        return f"{gname} * 100000.0", "1e-5/s", lambda x: x * 1e5
    if v == "VIS":
        return f"{gname} / 1000.0", "km", lambda x: x / 1000.0
    if v == "SNOD":
        return f"{gname} * 100.0", "cm", lambda x: x * 100.0
    if v in ACCUM_PRECIP_VARS:
        span = fm.get("span_hours")
        unit = f"mm/{span}h" if span else "mm"
        return gname, unit, lambda x: x
    if v in VAR_BASE_UNITS:
        return gname, VAR_BASE_UNITS[v], lambda x: x
    return gname, fm.get("raw_unit") or "SI", lambda x: x


def infer_display_unit(var: str, gname: str, script_text: str, raw_unit: str = "", field_meta: dict | None = None) -> str:
    v = var.upper()
    s = script_text or ""
    fm = field_meta or {}

    if v in ("TMP", "DPT", "TMAX", "TMIN", "TSOIL", "APTMP"):
        return "deg C" if "273.15" in s else "K"
    if v in ("PRMSL", "MSLET", "PRES"):
        if re.search(rf"{re.escape(gname)}[^\n]*?/\s*100(?:\.0)?\b", s):
            return "hPa"
        return "Pa"
    if v == "HGT":
        if re.search(r"HGT_[^\n]*?/\s*10(?:\.0)?\b", s):
            return "dam"
        return "gpm"
    if v in ("UGRD", "VGRD", "GUST", "WIND", "WSPD"):
        if "1.94" in s:
            return "kt"
        if "3.6" in s:
            return "km/h"
        return "m/s"
    if v == "SPFH" and "1000" in s:
        return "g/kg"
    if v == "PRATE" and "3600" in s:
        return "mm/h"
    if v == "ABSV" and ("1e5" in s.lower() or "100000" in s):
        return "1e-5/s"
    if v == "VIS" and re.search(rf"{re.escape(gname)}[^\n]*?/\s*1000(?:\.0)?\b", s):
        return "km"
    if v == "SNOD" and re.search(rf"{re.escape(gname)}[^\n]*?\*\s*100(?:\.0)?\b", s):
        return "cm"
    if v in ACCUM_PRECIP_VARS:
        span = fm.get("span_hours")
        return f"mm/{span}h" if span else "mm"
    if v in VAR_BASE_UNITS:
        return VAR_BASE_UNITS[v]
    return raw_unit or "SI"


def convert_point_value(var: str, unit: str, val: float) -> float:
    """Ensures point-probe values use the exact same unit as the rendered map."""
    v = var.upper()
    if v in ("TMP", "DPT", "TMAX", "TMIN", "TSOIL", "APTMP") and unit == "deg C":
        return val - 273.15
    if v in ("PRMSL", "MSLET", "PRES") and unit == "hPa":
        return val / 100.0
    if v == "HGT" and unit == "dam":
        return val / 10.0
    if v in ("UGRD", "VGRD", "GUST", "WIND", "WSPD"):
        if unit == "kt":
            return val * 1.943844
        if unit == "km/h":
            return val * 3.6
    if v == "SPFH" and unit == "g/kg":
        return val * 1000.0
    if v == "PRATE" and unit == "mm/h":
        return val * 3600.0
    if v == "ABSV" and unit == "1e-5/s":
        return val * 1e5
    if v == "VIS" and unit == "km":
        return val / 1000.0
    if v == "SNOD" and unit == "cm":
        return val * 100.0
    return val


def build_units_bar_gs(units_map: dict, date_ymd: str, run_hh: str, fhour: int) -> list:
    grouped = {}
    has_u = any(k.startswith("UGRD_") for k in units_map)
    has_v = any(k.startswith("VGRD_") for k in units_map)
    for gname, unit in units_map.items():
        if not unit:
            continue
        var, lvl = (gname.split("_", 1) + [""])[:2]
        if var in ("UGRD", "VGRD") and has_u and has_v:
            var = "WIND"
        key = (var, unit)
        grouped.setdefault(key, [])
        if lvl and lvl not in grouped[key]:
            grouped[key].append(lvl)

    parts = []
    for (var, unit), lvls in grouped.items():
        if len(lvls) == 1:
            parts.append(f"{var}({lvls[0]}): {unit}")
        else:
            parts.append(f"{var}: {unit}")

    unit_str = ", ".join(parts) if parts else "SI"
    init_dt = datetime.strptime(f"{date_ymd}{run_hh}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
    valid_dt = init_dt + timedelta(hours=fhour)
    time_str = (
        f"Init: {init_dt.strftime('%Y-%m-%d %HZ')} | "
        f"Valid: {valid_dt.strftime('%a %Y-%m-%d %HZ')} (+{fhour:03d}h)"
    )
    text = f"GFS 0.25 | {unit_str} | {time_str}".replace("'", "")

    if len(text) <= 84:
        sx, sy = "0.088", "0.098"
    elif len(text) <= 104:
        sx, sy = "0.074", "0.084"
    else:
        text = text[:112] + "..."
        sx, sy = "0.066", "0.076"

    return [
        "'set rgb 96 241 245 249'",
        "'set line 96'",
        "'draw recf 0.15 0.04 9.15 0.34'",
        "'set line 98 1 2'",
        "'draw rec 0.15 0.04 9.15 0.34'",
        "'set string 98 l 4 0'",
        f"'set strsiz {sx} {sy}'",
        f"'draw string 0.24 0.19 {text}'",
    ]


def build_compare_runs_dataset(cmp_cfg: dict, base_date_ymd: str, body_gs: str, domain: dict, work_dir: Path):
    t_start = time.perf_counter()

    if (domain["lat_max"] - domain["lat_min"]) > 10.0 or (domain["lon_max"] - domain["lon_min"]) > 10.0:
        raise ValueError("Multi-run comparison domain must be at most 10 x 10 degrees (e.g. around a single city).")

    if cmp_cfg["date_mode"] == "yesterday":
        target_ymd = (datetime.now(timezone.utc).date() - timedelta(days=1)).strftime("%Y%m%d")
    elif re.fullmatch(r"\d{8}", cmp_cfg["date_mode"]):
        target_ymd = cmp_cfg["date_mode"]
    else:
        target_ymd = base_date_ymd

    runs = cmp_cfg["runs"]
    step = cmp_cfg["step"]
    maxh = cmp_cfg["maxh"]
    fhours = list(range(0, maxh + 1, step))
    base_vars = extract_compare_base_vars(body_gs, runs)

    tasks = [(r, h, v, slvl, nlev) for r in runs for h in fhours for (v, slvl, nlev) in base_vars]
    if len(tasks) > 400:
        raise ValueError(f"Too many comparison steps ({len(tasks)} files; max 400). Increase step or reduce maxh.")

    def fetch_one(task):
        run_hh, fhr, var, slvl, nlev = task
        run_dt = datetime.strptime(f"{target_ymd}{run_hh}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
        valid_dt = run_dt + timedelta(hours=fhr)
        url = build_data_url(target_ymd, run_hh, fhr, var, nlev, domain)
        req = urllib.request.Request(url, headers={"User-Agent": "wxmaps.net/1.0"})

        raw = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=40) as resp:
                    data = resp.read()
                if len(data) >= 100 and data.startswith(b"GRIB"):
                    raw = data
                    break
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(1.2 * (attempt + 1))
                    continue
                break
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(1.2 * (attempt + 1))

        if raw is None:
            return {"ok": False, "bytes": 0}

        tmp_path = work_dir / f"cmp_{var}_{slvl}_{run_hh}_f{fhr:03d}.grib2"
        tmp_path.write_bytes(raw)
        try:
            la, lo, arr, _ = read_grid_file_with_meta(tmp_path, domain["lon_min"], var_code=var)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

        return {
            "ok": True,
            "run": run_hh,
            "key": f"{grads_var_name(var, nlev)}_{run_hh}",
            "valid_dt": valid_dt,
            "lats": la,
            "lons": lo,
            "arr": arr,
            "bytes": len(raw),
        }

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(fetch_one, tasks))

    ok_res = [r for r in results if r.get("ok")]
    if not ok_res:
        raise RuntimeError(f"No GFS files downloaded for {target_ymd} runs {runs}.")

    min_t = min(r["valid_dt"] for r in ok_res)
    max_t = max(r["valid_dt"] for r in ok_res)
    total_steps = int((max_t - min_t).total_seconds() // (step * 3600)) + 1
    time_axis = [min_t + timedelta(hours=i * step) for i in range(total_steps)]
    time_index = {t: i for i, t in enumerate(time_axis)}

    lats = ok_res[0]["lats"]
    lons = ok_res[0]["lons"]
    nj, ni = len(lats), len(lons)

    out_nc = work_dir / "data.nc"
    with Dataset(out_nc, "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("time", len(time_axis))
        ds.createDimension("lat", nj)
        ds.createDimension("lon", ni)

        v_time = ds.createVariable("time", "f8", ("time",))
        v_time.units = f"hours since {min_t.strftime('%Y-%m-%d %H:%M:%S')}"
        v_time.calendar = "standard"
        v_time[:] = [(t - min_t).total_seconds() / 3600.0 for t in time_axis]

        v_lat = ds.createVariable("lat", "f4", ("lat",))
        v_lat.units = "degrees_north"
        v_lat.axis = "Y"
        v_lat[:] = lats

        v_lon = ds.createVariable("lon", "f4", ("lon",))
        v_lon.units = "degrees_east"
        v_lon.axis = "X"
        v_lon[:] = lons

        for v, _, nlev in base_vars:
            base_gname = grads_var_name(v, nlev)
            for r_hh in runs:
                vname = f"{base_gname}_{r_hh}"
                cube = np.full((len(time_axis), nj, ni), -9999.0, dtype=np.float32)
                for rec in ok_res:
                    if rec["key"] != vname:
                        continue
                    ti = time_index.get(rec["valid_dt"])
                    if ti is not None and rec["arr"].shape == (nj, ni):
                        cube[ti] = rec["arr"]
                nv = ds.createVariable(vname, "f4", ("time", "lat", "lon"), fill_value=-9999.0)
                nv.missing_value = np.float32(-9999.0)
                nv[:] = cube

    dl_sec = round(time.perf_counter() - t_start, 2)
    dl_mb = round(sum(r["bytes"] for r in results) / (1024 * 1024), 2)
    bench = {
        "cmp_date": f"{target_ymd[:4]}-{target_ymd[4:6]}-{target_ymd[6:8]}",
        "t_count": len(time_axis),
        "dl_sec": dl_sec,
        "dl_mb": dl_mb,
        "dl_files": len(ok_res),
        "dl_requested": len(tasks),
        "step_hours": step,
        "max_hour": maxh,
    }
    return out_nc, bench


def write_netcdf(nc_path: Path, grids: dict, lats: np.ndarray, lons: np.ndarray, date_ymd: str, run_hh: str, fhour: int):
    valid_dt = datetime.strptime(f"{date_ymd}{run_hh}", "%Y%m%d%H") + timedelta(hours=fhour)
    with Dataset(nc_path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("lat", len(lats))
        ds.createDimension("lon", len(lons))

        v_time = ds.createVariable("time", "f8", ("time",))
        v_time.units = valid_dt.strftime("hours since %Y-%m-%d %H:00:00")
        v_time.calendar = "standard"
        v_time[:] = [0.0]

        v_lat = ds.createVariable("lat", "f4", ("lat",))
        v_lat.units = "degrees_north"
        v_lat.axis = "Y"
        v_lat[:] = lats

        v_lon = ds.createVariable("lon", "f4", ("lon",))
        v_lon.units = "degrees_east"
        v_lon.axis = "X"
        v_lon[:] = lons

        for name, arr in grids.items():
            var = ds.createVariable(name, "f4", ("time", "lat", "lon"), fill_value=-9999.0)
            var.missing_value = np.float32(-9999.0)
            var[0, :, :] = arr


def _pressure_mb_from_level(level_short: str):
    m = re.fullmatch(r"(\d+)mb", (level_short or "").strip(), re.IGNORECASE)
    return int(m.group(1)) if m else None


def resolve_palette_name(requested: str, var: str, level_short: str) -> str:
    req = (requested or "auto").strip().lower()
    v = (var or "").upper()
    pmb = _pressure_mb_from_level(level_short)

    # Fix common mismatches even when explicit palette was sent from UI
    if v == "SNOD" and req in ("auto", "precip", "vvel"):
        return "snow"
    if v == "PRATE" and req in ("auto", "precip"):
        return "precip_rate"
    if v == "CIN" and req in ("auto", "cape"):
        return "cin"
    if req == "temp":
        if pmb is not None and pmb <= 350:
            return "temp_upper"
        if pmb is not None and pmb <= 600:
            return "temp_500"
        if pmb is not None and pmb <= 850:
            return "temp_850"
        return "temp_2m"

    if req != "auto":
        return req

    # Smart scientific auto-selection
    if v in ACCUM_PRECIP_VARS:
        return "precip"
    if v == "PRATE":
        return "precip_rate"
    if v == "PWAT":
        return "pwat"
    if v == "SNOD":
        return "snow"
    if v == "WEASD":
        return "snow_we"
    if v == "DPT":
        return "dpt"
    if v in ("TMP", "TMAX", "TMIN", "APTMP", "TSOIL"):
        if pmb is not None and pmb <= 350:
            return "temp_upper"
        if pmb is not None and pmb <= 600:
            return "temp_500"
        if pmb is not None and pmb <= 850:
            return "temp_850"
        return "temp_2m"
    if v == "VVEL":
        return "vvel"
    if v == "RH":
        return "rh"
    if v in ("TCDC", "LCDC", "MCDC", "HCDC"):
        return "cloud"
    if v == "CAPE":
        return "cape"
    if v == "CIN":
        return "cin"
    if v in ("UGRD", "VGRD"):
        return "wind_comp"
    if v in ("GUST", "WIND", "WSPD"):
        return "jet" if (pmb is not None and pmb <= 400) else "wind"
    if v in ("PRMSL", "MSLET"):
        return "mslp"
    if v in ("REFC", "REFD"):
        return "refl"
    if v == "ABSV":
        return "vort"
    if v == "SPFH":
        return "spfh"
    if v == "VIS":
        return "vis"
    if v in ("LFTX", "4LFTX"):
        return "li"
    if v == "HLCY":
        return "srh"
    if v in ("DSWRF", "DLWRF", "USWRF", "ULWRF"):
        return "rad"
    return "auto"


def palette_commands(palette: str) -> str:
    if palette == "vvel":
        # Omega (Pa/s): Negative = Ascent (Blue/Purple), Positive = Subsidence (Orange/Red)
        return "\n".join([
            "'set rgb 31  45  20 140'",
            "'set rgb 32  25  75 205'",
            "'set rgb 33  75 150 240'",
            "'set rgb 34 165 215 255'",
            "'set rgb 35 247 248 250'",
            "'set rgb 36 255 220 150'",
            "'set rgb 37 248 155  70'",
            "'set rgb 38 225  75  40'",
            "'set rgb 39 155  15  25'",
            "'set clevs -2.0 -1.0 -0.5 -0.2 0.2 0.5 1.0 2.0'",
            "'set ccols 31 32 33 34 35 36 37 38 39'",
        ])

    if palette in ("temp_2m", "temp"):
        # Regular 4 deg C steps from -28 to +40 deg C (19 colors)
        return "\n".join([
            "'set rgb 20  70   0 115'",
            "'set rgb 21 115  20 175'",
            "'set rgb 22  55  35 195'",
            "'set rgb 23  15  80 220'",
            "'set rgb 24  30 135 245'",
            "'set rgb 25  85 185 255'",
            "'set rgb 26 165 225 255'",
            "'set rgb 27 220 245 255'",
            "'set rgb 28 215 248 215'",
            "'set rgb 29 145 225 145'",
            "'set rgb 30  65 190  75'",
            "'set rgb 31 185 225  65'",
            "'set rgb 32 255 235  60'",
            "'set rgb 33 255 180  30'",
            "'set rgb 34 250 115  20'",
            "'set rgb 35 225  45  25'",
            "'set rgb 36 175  10  30'",
            "'set rgb 37 125   0  55'",
            "'set rgb 38  80   0  55'",
            "'set clevs -28 -24 -20 -16 -12 -8 -4 0 4 8 12 16 20 24 28 32 36 40'",
            "'set ccols 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38'",
        ])

    if palette == "temp_850":
        # Regular 4 deg C steps from -28 to +28 deg C (16 colors)
        return "\n".join([
            "'set rgb 20  70   0 115'",
            "'set rgb 21 115  20 175'",
            "'set rgb 22  55  35 195'",
            "'set rgb 23  15  80 220'",
            "'set rgb 24  30 135 245'",
            "'set rgb 25  85 185 255'",
            "'set rgb 26 165 225 255'",
            "'set rgb 27 220 245 255'",
            "'set rgb 28 215 248 215'",
            "'set rgb 29 130 220 130'",
            "'set rgb 30  65 185  75'",
            "'set rgb 31 255 235  60'",
            "'set rgb 32 255 170  25'",
            "'set rgb 33 240  95  20'",
            "'set rgb 34 200  25  25'",
            "'set rgb 35 135   0  40'",
            "'set clevs -28 -24 -20 -16 -12 -8 -4 0 4 8 12 16 20 24 28'",
            "'set ccols 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35'",
        ])

    if palette == "temp_500":
        # 500 hPa synoptic temperature: -48 to -4 deg C (4 deg C steps)
        return "\n".join([
            "'set rgb 21  70   0 115'",
            "'set rgb 22 115  20 175'",
            "'set rgb 23  60  40 200'",
            "'set rgb 24  20  90 225'",
            "'set rgb 25  50 150 245'",
            "'set rgb 26 125 205 255'",
            "'set rgb 27 195 240 235'",
            "'set rgb 28 145 225 145'",
            "'set rgb 29 225 235  80'",
            "'set rgb 30 255 185  40'",
            "'set rgb 31 245 110  25'",
            "'set rgb 32 205  30  30'",
            "'set rgb 33 135   0  35'",
            "'set clevs -48 -44 -40 -36 -32 -28 -24 -20 -16 -12 -8 -4'",
            "'set ccols 21 22 23 24 25 26 27 28 29 30 31 32 33'",
        ])

    if palette == "temp_upper":
        # 300-200 hPa temperature: -72 to -28 deg C
        return "\n".join([
            "'set rgb 21  65   0 115'",
            "'set rgb 22 105  20 175'",
            "'set rgb 23  50  50 205'",
            "'set rgb 24  20 105 230'",
            "'set rgb 25  75 170 250'",
            "'set rgb 26 155 220 255'",
            "'set rgb 27 185 240 185'",
            "'set rgb 28 240 235  90'",
            "'set rgb 29 255 175  40'",
            "'set rgb 30 235  90  25'",
            "'set rgb 31 185  20  30'",
            "'set rgb 32 120   0  40'",
            "'set clevs -72 -68 -64 -60 -56 -52 -48 -44 -40 -36 -32'",
            "'set ccols 21 22 23 24 25 26 27 28 29 30 31 32'",
        ])

    if palette == "dpt":
        # Dewpoint (deg C): brown/dry -> green/humid -> tropical cyan/magenta
        return "\n".join([
            "'set rgb 21 155 105  60'",
            "'set rgb 22 195 155 105'",
            "'set rgb 23 230 205 160'",
            "'set rgb 24 245 235 205'",
            "'set rgb 25 215 245 205'",
            "'set rgb 26 155 225 145'",
            "'set rgb 27  85 195  95'",
            "'set rgb 28  35 160  90'",
            "'set rgb 29  20 135 135'",
            "'set rgb 30  30 110 185'",
            "'set rgb 31  95  75 195'",
            "'set rgb 32 155  45 175'",
            "'set clevs -20 -15 -10 -5 0 4 8 12 16 20 24'",
            "'set ccols 21 22 23 24 25 26 27 28 29 30 31 32'",
        ])

    if palette == "precip":
        # Accumulated Precipitation (mm): visible from 0.1 mm up to 100+ mm
        return "\n".join([
            "'set rgb 40 255 255 255'",
            "'set rgb 41 220 244 255'",
            "'set rgb 42 168 222 255'",
            "'set rgb 43 105 182 255'",
            "'set rgb 44  45 125 235'",
            "'set rgb 45  35 175  85'",
            "'set rgb 46 125 215  75'",
            "'set rgb 47 250 230  55'",
            "'set rgb 48 250 155  25'",
            "'set rgb 49 230  55  35'",
            "'set rgb 50 180  20  80'",
            "'set rgb 51 140  20 175'",
            "'set rgb 52  85  10 120'",
            "'set clevs 0.1 0.5 1 2 5 10 15 25 40 60 80 100'",
            "'set ccols 40 41 42 43 44 45 46 47 48 49 50 51 52'",
        ])

    if palette == "precip_rate":
        # Hourly Precipitation Rate (mm/h) from PRATE * 3600
        return "\n".join([
            "'set rgb 40 255 255 255'",
            "'set rgb 41 218 243 255'",
            "'set rgb 42 158 216 255'",
            "'set rgb 43  90 170 250'",
            "'set rgb 44  35 115 230'",
            "'set rgb 45  40 185  85'",
            "'set rgb 46 150 225  65'",
            "'set rgb 47 250 225  45'",
            "'set rgb 48 250 140  20'",
            "'set rgb 49 225  40  35'",
            "'set rgb 50 175  20 115'",
            "'set rgb 51 120  15 165'",
            "'set clevs 0.1 0.3 0.6 1 2 4 7 12 20 35 50'",
            "'set ccols 40 41 42 43 44 45 46 47 48 49 50 51'",
        ])

    if palette == "pwat":
        # Precipitable Water (mm)
        return "\n".join([
            "'set rgb 41 245 235 215'",
            "'set rgb 42 225 245 215'",
            "'set rgb 43 175 230 185'",
            "'set rgb 44 115 210 165'",
            "'set rgb 45  55 180 160'",
            "'set rgb 46  30 145 185'",
            "'set rgb 47  35 100 205'",
            "'set rgb 48  75  65 190'",
            "'set rgb 49 135  45 175'",
            "'set rgb 50 190  35 135'",
            "'set rgb 51 130  15  80'",
            "'set clevs 5 10 15 20 25 30 35 40 50 60'",
            "'set ccols 41 42 43 44 45 46 47 48 49 50 51'",
        ])

    if palette == "snow":
        # Snow depth (cm) from SNOD * 100
        return "\n".join([
            "'set rgb 70 255 255 255'",
            "'set rgb 71 224 242 254'",
            "'set rgb 72 165 216 255'",
            "'set rgb 73  96 165 250'",
            "'set rgb 74  37  99 235'",
            "'set rgb 75  79  70 229'",
            "'set rgb 76 124  58 237'",
            "'set rgb 77 168  85 247'",
            "'set rgb 78 192  38 211'",
            "'set rgb 79 157  23  77'",
            "'set rgb 80  95  10  50'",
            "'set clevs 1 3 5 10 20 35 50 75 100 150'",
            "'set ccols 70 71 72 73 74 75 76 77 78 79 80'",
        ])

    if palette == "snow_we":
        # Snow Water Equivalent (mm = kg/m2)
        return "\n".join([
            "'set rgb 70 255 255 255'",
            "'set rgb 71 224 242 254'",
            "'set rgb 72 165 216 255'",
            "'set rgb 73  96 165 250'",
            "'set rgb 74  37  99 235'",
            "'set rgb 75  99  62 212'",
            "'set rgb 76 147  51 234'",
            "'set rgb 77 192  38 211'",
            "'set rgb 78 131  24  67'",
            "'set clevs 2 5 10 20 35 50 75 100'",
            "'set ccols 70 71 72 73 74 75 76 77 78'",
        ])

    if palette == "rh":
        return "\n".join([
            "'set rgb 50 245 225 185'",
            "'set rgb 51 250 242 215'",
            "'set rgb 52 232 248 215'",
            "'set rgb 53 185 235 185'",
            "'set rgb 54 125 215 165'",
            "'set rgb 55  65 185 160'",
            "'set rgb 56  30 145 170'",
            "'set rgb 57  20 100 165'",
            "'set rgb 58  15  55 135'",
            "'set clevs 20 30 40 50 60 70 80 90'",
            "'set ccols 50 51 52 53 54 55 56 57 58'",
        ])

    if palette == "cloud":
        return "\n".join([
            "'set rgb 50 255 255 255'",
            "'set rgb 51 235 242 250'",
            "'set rgb 52 205 218 232'",
            "'set rgb 53 170 188 208'",
            "'set rgb 54 135 155 180'",
            "'set rgb 55 100 120 145'",
            "'set rgb 56  65  82 105'",
            "'set clevs 15 30 45 60 75 90'",
            "'set ccols 50 51 52 53 54 55 56'",
        ])

    if palette == "cape":
        return "\n".join([
            "'set rgb 60 255 255 255'",
            "'set rgb 61 225 248 220'",
            "'set rgb 62 165 235 145'",
            "'set rgb 63 245 240 105'",
            "'set rgb 64 255 190  55'",
            "'set rgb 65 250 125  30'",
            "'set rgb 66 225  45  30'",
            "'set rgb 67 175  20  95'",
            "'set rgb 68 120  15 145'",
            "'set clevs 100 250 500 1000 1500 2000 2500 3500'",
            "'set ccols 60 61 62 63 64 65 66 67 68'",
        ])

    if palette == "cin":
        # Negative J/kg convective inhibition
        return "\n".join([
            "'set rgb 60  80  20 115'",
            "'set rgb 61 125  40 165'",
            "'set rgb 62  70  85 195'",
            "'set rgb 63  85 145 225'",
            "'set rgb 64 145 195 245'",
            "'set rgb 65 205 230 252'",
            "'set rgb 66 235 245 255'",
            "'set rgb 67 255 255 255'",
            "'set clevs -400 -300 -200 -150 -100 -50 -25'",
            "'set ccols 60 61 62 63 64 65 66 67'",
        ])

    if palette == "wind":
        # Near-surface wind / gusts (m/s)
        return "\n".join([
            "'set rgb 60 255 255 255'",
            "'set rgb 61 215 242 255'",
            "'set rgb 62 145 215 250'",
            "'set rgb 63  80 190 140'",
            "'set rgb 64 185 225  70'",
            "'set rgb 65 255 225  50'",
            "'set rgb 66 255 150  25'",
            "'set rgb 67 230  55  30'",
            "'set rgb 68 180  20 105'",
            "'set rgb 69 120  15 150'",
            "'set clevs 4 8 12 16 20 25 30 35 45'",
            "'set ccols 60 61 62 63 64 65 66 67 68 69'",
        ])

    if palette == "jet":
        # Upper-level jet stream speed (m/s)
        return "\n".join([
            "'set rgb 60 255 255 255'",
            "'set rgb 61 210 235 255'",
            "'set rgb 62 135 195 250'",
            "'set rgb 63  60 145 235'",
            "'set rgb 64  50 185 125'",
            "'set rgb 65 235 225  60'",
            "'set rgb 66 250 145  25'",
            "'set rgb 67 225  45  35'",
            "'set rgb 68 175  25 135'",
            "'set rgb 69 115  20 165'",
            "'set clevs 20 30 40 50 60 70 80 90 100'",
            "'set ccols 60 61 62 63 64 65 66 67 68 69'",
        ])

    if palette == "wind_comp":
        # Diverging U/V wind component (m/s)
        return "\n".join([
            "'set rgb 31  30  40 155'",
            "'set rgb 32  40  95 215'",
            "'set rgb 33  95 160 245'",
            "'set rgb 34 175 215 255'",
            "'set rgb 35 247 248 250'",
            "'set rgb 36 255 215 160'",
            "'set rgb 37 250 150  75'",
            "'set rgb 38 220  65  40'",
            "'set rgb 39 145  15  30'",
            "'set clevs -40 -25 -15 -5 5 15 25 40'",
            "'set ccols 31 32 33 34 35 36 37 38 39'",
        ])

    if palette == "mslp":
        # Mean sea level pressure (hPa)
        return "\n".join([
            "'set rgb 21  85  15 135'",
            "'set rgb 22  55  45 195'",
            "'set rgb 23  30 110 230'",
            "'set rgb 24  95 180 250'",
            "'set rgb 25 175 225 255'",
            "'set rgb 26 235 248 235'",
            "'set rgb 27 255 245 180'",
            "'set rgb 28 255 205 105'",
            "'set rgb 29 245 140  55'",
            "'set rgb 30 215  65  35'",
            "'set rgb 31 155  20  30'",
            "'set clevs 970 980 990 996 1002 1008 1014 1020 1026 1034'",
            "'set ccols 21 22 23 24 25 26 27 28 29 30 31'",
        ])

    if palette == "refl":
        # NWS Radar Reflectivity (dBZ)
        return "\n".join([
            "'set rgb 40 255 255 255'",
            "'set rgb 41 160 235 255'",
            "'set rgb 42  65 195 250'",
            "'set rgb 43  25 130 230'",
            "'set rgb 44  45 215  75'",
            "'set rgb 45  20 165  45'",
            "'set rgb 46 250 235  45'",
            "'set rgb 47 245 155  20'",
            "'set rgb 48 230  35  25'",
            "'set rgb 49 175  15  35'",
            "'set rgb 50 220  50 220'",
            "'set rgb 51 140  25 180'",
            "'set clevs 5 10 15 20 25 30 35 40 45 50 55'",
            "'set ccols 40 41 42 43 44 45 46 47 48 49 50 51'",
        ])

    if palette == "vort":
        # Absolute Vorticity (1e-5 / s)
        return "\n".join([
            "'set rgb 31  70 130 225'",
            "'set rgb 32 165 210 250'",
            "'set rgb 33 250 250 250'",
            "'set rgb 34 255 240 165'",
            "'set rgb 35 255 195  85'",
            "'set rgb 36 250 130  40'",
            "'set rgb 37 225  55  30'",
            "'set rgb 38 175  20  65'",
            "'set rgb 39 115  15 110'",
            "'set clevs -5 0 5 10 15 20 25 35'",
            "'set ccols 31 32 33 34 35 36 37 38 39'",
        ])

    if palette == "spfh":
        # Specific Humidity (g/kg)
        return "\n".join([
            "'set rgb 50 245 235 210'",
            "'set rgb 51 220 245 205'",
            "'set rgb 52 165 230 165'",
            "'set rgb 53  95 205 150'",
            "'set rgb 54  40 175 160'",
            "'set rgb 55  25 135 185'",
            "'set rgb 56  40  90 195'",
            "'set rgb 57  95  55 185'",
            "'set rgb 58 155  35 155'",
            "'set clevs 1 2 4 6 8 10 14 18'",
            "'set ccols 50 51 52 53 54 55 56 57 58'",
        ])

    if palette == "vis":
        # Visibility (km) — red/fog at low visibility, white/clear at >15 km
        return "\n".join([
            "'set rgb 50 165  20  30'",
            "'set rgb 51 225  65  35'",
            "'set rgb 52 250 150  45'",
            "'set rgb 53 255 220  95'",
            "'set rgb 54 220 240 165'",
            "'set rgb 55 215 240 252'",
            "'set rgb 56 242 250 255'",
            "'set rgb 57 255 255 255'",
            "'set clevs 0.2 0.5 1 2 5 10 15'",
            "'set ccols 50 51 52 53 54 55 56 57'",
        ])

    if palette == "li":
        # Lifted Index (deg C) — negative = unstable (red/orange), positive = stable (blue)
        return "\n".join([
            "'set rgb 31 145  15  80'",
            "'set rgb 32 215  35  35'",
            "'set rgb 33 250 120  35'",
            "'set rgb 34 255 205  75'",
            "'set rgb 35 255 245 185'",
            "'set rgb 36 225 245 255'",
            "'set rgb 37 155 210 250'",
            "'set rgb 38  85 160 235'",
            "'set rgb 39  40 100 200'",
            "'set clevs -8 -6 -4 -2 0 2 4 6'",
            "'set ccols 31 32 33 34 35 36 37 38 39'",
        ])

    if palette == "srh":
        # Storm Relative Helicity (m2/s2)
        return "\n".join([
            "'set rgb 60 255 255 255'",
            "'set rgb 61 220 245 220'",
            "'set rgb 62 150 225 145'",
            "'set rgb 63 250 235  90'",
            "'set rgb 64 255 165  40'",
            "'set rgb 65 230  65  30'",
            "'set rgb 66 175  20 100'",
            "'set rgb 67 115  15 150'",
            "'set clevs 50 100 150 200 300 400 500'",
            "'set ccols 60 61 62 63 64 65 66 67'",
        ])

    if palette == "rad":
        # Radiation flux (W/m2)
        return "\n".join([
            "'set rgb 60 245 248 252'",
            "'set rgb 61 220 238 255'",
            "'set rgb 62 175 225 245'",
            "'set rgb 63 185 235 165'",
            "'set rgb 64 250 235  95'",
            "'set rgb 65 255 180  45'",
            "'set rgb 66 245 105  25'",
            "'set rgb 67 205  35  30'",
            "'set rgb 68 140  15  35'",
            "'set clevs 50 150 250 350 450 550 700 850'",
            "'set ccols 60 61 62 63 64 65 66 67 68'",
        ])

    return ""


def _default_contour_cint(var: str, level_short: str, is_diff: bool = False) -> str:
    v = var.upper()
    pmb = _pressure_mb_from_level(level_short)
    if v in ("PRMSL", "MSLET", "PRES"):
        return "4"
    if v == "HGT":
        if is_diff:
            return "60"
        if pmb is not None and pmb <= 350:
            return "120"
        if pmb is not None and pmb >= 800:
            return "30"
        return "60"
    if v in ("TMP", "DPT", "TMAX", "TMIN", "APTMP"):
        return "2" if is_diff else "4"
    if v == "RH":
        return "10"
    return ""


def generate_default_body(
    payload: dict,
    date_ymd: str,
    run_hh: str,
    fhour: int,
    fields_meta: dict | None = None,
) -> str:
    fields_meta = fields_meta or {}
    primary = payload.get("primary", {})
    p_var = primary.get("var", "VVEL").upper()
    p_lvl = source_level_from_any(primary.get("level", "700_mb"))
    p_short = short_level_from_source(p_lvl)

    if p_var in ("WIND", "WSPD"):
        u_gname = grads_var_name("UGRD", p_lvl)
        v_gname = grads_var_name("VGRD", p_lvl)
        p_gname = f"WIND_{p_short}"
        p_expr = f"mag({u_gname},{v_gname})"
        p_unit = "m/s"
    else:
        p_gname = grads_var_name(p_var, p_lvl)
        p_expr, p_unit, _ = get_standard_transform(p_var, p_gname, fields_meta.get(p_gname))

    pal_name = resolve_palette_name(primary.get("palette", "auto"), p_var, p_short)
    pal = palette_commands(pal_name)

    lines = [
        "'set parea 0.85 10.35 1.32 7.78'",
        "'set gxout shaded'",
        pal,
        f"'d {p_expr}'",
        f"'run cbarn.gs {p_unit}'",
    ]

    overlay = payload.get("overlay", {})
    mode = overlay.get("mode", "none")
    overlay_label = ""
    if mode == "contour" and overlay.get("var"):
        o_var = overlay["var"].upper()
        o_lvl = source_level_from_any(overlay.get("level", "500_mb"))
        o_short = short_level_from_source(o_lvl)
        o_gname = grads_var_name(o_var, o_lvl)
        o_expr, o_unit, _ = get_standard_transform(o_var, o_gname, fields_meta.get(o_gname))
        overlay_label = f" + {o_gname} ({o_unit})"
        cint = str(overlay.get("cint") or "").strip() or _default_contour_cint(o_var, o_short, is_diff=False)
        lines.append("'set gxout contour'")
        if cint:
            lines.append(f"'set cint {cint}'")
        lines.append("'set rgb 85 35 35 35'")
        lines.append("'set ccolor 85'")
        lines.append("'set cthick 4'")
        lines.append("'set clab masked'")
        lines.append(f"'d {o_expr}'")
    elif mode == "diff" and overlay.get("var_a") and overlay.get("var_b"):
        a_var = overlay["var_a"].upper()
        b_var = overlay["var_b"].upper()
        a_lvl = source_level_from_any(overlay["level_a"])
        b_lvl = source_level_from_any(overlay["level_b"])
        a_short = short_level_from_source(a_lvl)
        a_name = grads_var_name(a_var, a_lvl)
        b_name = grads_var_name(b_var, b_lvl)
        if a_var in ("TMP", "DPT", "TMAX", "TMIN", "APTMP"):
            d_unit = "deg C"
            diff_expr = f"{a_name} - {b_name}"
        elif a_var in ("PRMSL", "MSLET", "PRES"):
            d_unit = "hPa"
            diff_expr = f"({a_name} - {b_name}) / 100.0"
        else:
            _, d_unit, _ = get_standard_transform(a_var, a_name, fields_meta.get(a_name))
            diff_expr = f"{a_name} - {b_name}"
        overlay_label = f" + {a_name}-{b_name} ({d_unit})"
        cint = str(overlay.get("cint") or "").strip() or _default_contour_cint(a_var, a_short, is_diff=True)
        lines.extend([
            "'set gxout contour'",
            f"'set cint {cint}'" if cint else "",
            "'set rgb 85 125 25 25'",
            "'set ccolor 85'",
            "'set cthick 4'",
            "'set clab masked'",
            f"'d {diff_expr}'",
        ])
    elif mode == "barbs":
        b_lvl = source_level_from_any(overlay.get("level") or p_lvl)
        u_b = grads_var_name("UGRD", b_lvl)
        v_b = grads_var_name("VGRD", b_lvl)
        b_short = short_level_from_source(b_lvl)
        overlay_label = f" + Wind Barbs ({b_short}, kt)"
        lines.extend([
            "'set gxout barb'",
            "'set ccolor 1'",
            "'set cthick 3'",
            f"'d skip({u_b}*1.94384,3,3);skip({v_b}*1.94384,3,3)'",
        ])

    init_dt = datetime.strptime(f"{date_ymd}{run_hh}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
    valid_dt = init_dt + timedelta(hours=fhour)
    default_title = (
        f"GFS 0.25 | {p_gname} ({p_unit}){overlay_label} | "
        f"Valid {valid_dt.strftime('%Y-%m-%d %HZ')} (+{fhour:03d}h)"
    )
    title = payload.get("title") or default_title
    safe_title = title.replace("'", "")
    lines.append(f"'draw title {safe_title}'")
    return "\n".join([ln for ln in lines if ln])


def main():
    job_id = re.sub(r"[^A-Za-z0-9_-]", "", os.environ.get("JOB_ID", "wxm_test"))[:32]
    payload = json.loads(os.environ.get("PAYLOAD_JSON", "{}"))

    work_dir = Path("/tmp/wxm_work")
    out_dir = Path("/tmp/out")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    date_ymd, run_hh = resolve_latest_run(payload.get("date", "auto"), payload.get("run", "00"))
    fhour = normalize_hour(payload.get("hour", 24))
    accum_mode = str(payload.get("accum_mode", "bucket")).lower()
    domain = payload.get("domain", {"lat_min": -90, "lat_max": 90, "lon_min": -180, "lon_max": 180})
    domain = {
        "lat_min": max(-90.0, min(90.0, float(domain.get("lat_min", -90)))),
        "lat_max": max(-90.0, min(90.0, float(domain.get("lat_max", 90)))),
        "lon_min": max(-180.0, min(360.0, float(domain.get("lon_min", -180)))),
        "lon_max": max(-180.0, min(360.0, float(domain.get("lon_max", 180)))),
    }

    init_dt = datetime.strptime(f"{date_ymd}{run_hh}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
    valid_dt = init_dt + timedelta(hours=fhour)

    meta = {
        "id": job_id,
        "status": "error",
        "title": payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h",
        "date": date_ymd,
        "run": run_hh,
        "hour": fhour,
        "valid_time": valid_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "domain": domain,
        "public": bool(payload.get("public", True)),
        "custom_script": bool(payload.get("custom_script")),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "point": None,
        "grads_log": "",
        "script_body": "",
        "error": "",
    }

    try:
        custom_body = (payload.get("custom_script") or "").strip()
        if custom_body:
            body_gs = sanitize_user_script(custom_body)
            domain = extract_domain_from_script(body_gs, domain)
            meta["domain"] = domain
        else:
            body_gs = ""

        grids = {}
        fields_meta = {}
        units_map = {}
        lats = lons = None
        clim_cfg = parse_climate_directive(body_gs) if custom_body else None
        cmp_cfg = parse_compare_directive(body_gs) if (custom_body and not clim_cfg) else None
        cmp_header = ""

        if clim_cfg:
            _, c_bench = build_climate_anomaly_dataset(clim_cfg, domain, work_dir)
            meta["benchmark"] = c_bench
            meta["units"] = {"TANOM": "deg C", "TMEAN": "deg C", "TCLIM": "deg C"}
            cmp_header = (
                f"t_count = {c_bench['t_count']}\n"
                f"anom_start = '{c_bench['anom_start']}'\n"
                f"anom_end = '{c_bench['anom_end']}'\n"
                f"anom_mean = '{c_bench['anom_mean']}'\n"
                f"a_lo = {c_bench['a_lo']}\n"
                f"a_hi = {c_bench['a_hi']}\n"
                f"tm_lo = {c_bench['tm_lo']}\n"
                f"tm_hi = {c_bench['tm_hi']}\n"
                f"dl_sec = {c_bench['dl_sec']}\n"
                f"dl_mb = {c_bench['dl_mb']}\n\n"
            )
        elif cmp_cfg:
            _, cmp_bench = build_compare_runs_dataset(cmp_cfg, date_ymd, body_gs, domain, work_dir)
            meta["benchmark"] = cmp_bench
            cmp_header = (
                f"t_count = {cmp_bench['t_count']}\n"
                f"dl_sec = {cmp_bench['dl_sec']}\n"
                f"dl_mb = {cmp_bench['dl_mb']}\n"
                f"dl_files = {cmp_bench['dl_files']}\n"
                f"cmp_date = '{cmp_bench['cmp_date']}'\n\n"
            )
        else:
            needed = set()
            if not custom_body:
                primary = payload.get("primary", {})
                p_var = (primary.get("var") or "VVEL").upper()
                p_lvl = source_level_from_any(primary.get("level", "700_mb"))
                if p_var in ("WIND", "WSPD"):
                    needed.add(("UGRD", p_lvl))
                    needed.add(("VGRD", p_lvl))
                else:
                    needed.add((p_var, p_lvl))

                overlay = payload.get("overlay", {})
                ov_mode = overlay.get("mode", "none")
                if ov_mode == "contour" and overlay.get("var"):
                    needed.add((overlay["var"].upper(), source_level_from_any(overlay.get("level", "500_mb"))))
                elif ov_mode == "diff" and overlay.get("var_a") and overlay.get("var_b"):
                    needed.add((overlay["var_a"].upper(), source_level_from_any(overlay["level_a"])))
                    needed.add((overlay["var_b"].upper(), source_level_from_any(overlay["level_b"])))
                elif ov_mode == "barbs":
                    b_lvl = source_level_from_any(overlay.get("level") or p_lvl)
                    needed.add(("UGRD", b_lvl))
                    needed.add(("VGRD", b_lvl))
            else:
                needed.update(extract_vars_from_script(body_gs))

            if not needed:
                raise ValueError("No dataset variables specified.")

            tasks = [(date_ymd, run_hh, fhour, v, l, domain, work_dir) for (v, l) in sorted(needed)]
            with ThreadPoolExecutor(max_workers=4) as ex:
                downloaded = list(ex.map(download_field, tasks))

            for gname, gpath in downloaded:
                var_code = gname.split("_", 1)[0]
                la, lo, arr, fmeta = read_grid_file_with_meta(
                    gpath, domain["lon_min"], var_code=var_code, accum_mode=accum_mode
                )
                if lats is None:
                    lats, lons = la, lo
                grids[gname] = arr
                fields_meta[gname] = fmeta

            if not custom_body:
                body_gs = generate_default_body(payload, date_ymd, run_hh, fhour, fields_meta)

            for gname in grids:
                var_code = gname.split("_", 1)[0]
                fmeta = fields_meta.get(gname, {})
                units_map[gname] = infer_display_unit(
                    var_code, gname, body_gs, fmeta.get("raw_unit", ""), field_meta=fmeta
                )

            write_netcdf(work_dir / "data.nc", grids, lats, lons, date_ymd, run_hh, fhour)

        meta["script_body"] = body_gs
        if units_map:
            meta["units"] = units_map
        if fields_meta:
            meta["grib_meta"] = {
                k: {
                    "step_range": v.get("step_range", ""),
                    "span_hours": v.get("span_hours"),
                    "step_type": v.get("step_type", ""),
                }
                for k, v in fields_meta.items()
            }

        (work_dir / "cbarn.gs").write_text(CBARN_GS, encoding="utf-8")

        header = "\n".join([
            "'reinit'",
            "'set display color white'",
            "'c'",
            "'sdfopen data.nc'",
            f"'set lat {domain['lat_min']} {domain['lat_max']}'",
            f"'set lon {domain['lon_min']} {domain['lon_max']}'",
            "'set mpdset hires'",
            "'set poli on'",
            "'set mpdraw on'",
            "'set map 1 1 9'",
            "'set mpt 0 1 1 9'",
            "'set mpt 1 1 1 7'",
            "'set mpt 2 off'",
            "'set grads off'",
            "'set grid on 3 15'",
        ])

        has_custom_bar = bool(cmp_cfg or clim_cfg or ("draw recf 0.15 0.04" in body_gs))
        units_bar_lines = [] if has_custom_bar else build_units_bar_gs(units_map, date_ymd, run_hh, fhour)

        footer = "\n".join([
            "'set vpage off'",
            "'set font 0'",
            "'set rgb 97 255 255 255'",
            "'set rgb 98 15 42 71'",
            *units_bar_lines,
            "'set line 97'",
            "'draw recf 9.25 0.04 10.95 0.34'",
            "'set line 98 1 3'",
            "'draw rec 9.25 0.04 10.95 0.34'",
            "'set string 98 c 6 0'",
            "'set strsiz 0.14 0.16'",
            "'draw string 10.10 0.19 wxmaps.net'",
            "'gxprint plot.png x1200 y850 white'",
            "'quit'",
        ])
        (work_dir / "plot.gs").write_text(f"{header}\n\n{cmp_header}{body_gs}\n\n{footer}\n", encoding="utf-8")

        safe_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(work_dir),
            "GADDIR": "/usr/share/grads",
            "GASCRP": str(work_dir),
        }
        proc = subprocess.run(
            ["grads", "-blc", "run plot.gs"],
            cwd=work_dir,
            env=safe_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        meta["grads_log"] = (proc.stdout + "\n" + proc.stderr).strip()[-3000:]

        png_src = work_dir / "plot.png"
        if not png_src.exists() or png_src.stat().st_size < 1000:
            raise RuntimeError(f"Plot could not be generated. GrADS log: {meta['grads_log'][-500:]}")

        shutil.copy2(png_src, out_dir / f"{job_id}.png")

        pt = payload.get("point")
        if pt and pt.get("lat") is not None and pt.get("lon") is not None and grids and lats is not None:
            plat, plon = float(pt["lat"]), float(pt["lon"])
            ilat = int(np.argmin(np.abs(lats - plat)))
            ilon = int(np.argmin(np.abs(lons - plon)))
            values = {}
            point_units = {}
            for k, v in grids.items():
                raw_val = float(v[ilat, ilon])
                if np.isfinite(raw_val) and abs(raw_val + 9999.0) > 1.0:
                    var_code = k.split("_", 1)[0]
                    disp_u = units_map.get(k, "")
                    conv_val = convert_point_value(var_code, disp_u, raw_val)
                    values[k] = round(conv_val, 3)
                    point_units[k] = disp_u
            meta["point"] = {
                "requested": {"lat": plat, "lon": plon},
                "grid": {"lat": round(float(lats[ilat]), 2), "lon": round(float(lons[ilon]), 2)},
                "values": values,
                "units": point_units,
            }

        meta["status"] = "ok"
        meta["image"] = f"output/{job_id}.png"
    except Exception as exc:
        meta["error"] = str(exc)

    (out_dir / f"{job_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {job_id} with status={meta['status']}")


if __name__ == "__main__":
    main()
