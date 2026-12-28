import json
import math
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

# Command-aware security patterns (prevents false positives in titles like "Open Sea" / "Return Flow")
FORBIDDEN_PATTERNS = [
    r"^\s*['\"]?\s*!(?!=)",
    r";\s*!",
    r"`",
    r"\bwrite\s*\(",
    r"\bread\s*\(",
    r"\bsdfopen\b",
    r"\bxdfopen\b",
    r"\bfwrite\b",
    r"\bgxprint\b",
    r"\bprintim\b",
    r"\benable\s+print\b",
    r"(?:^|;)\s*['\"]?\s*(?:open|reinit|quit|return|close)\b",
    r"(?:^|;)\s*['\"]?\s*run\s+(?!cbarn\.gs\b)",
]

ACCUM_PRECIP_VARS = {"APCP", "ACPCP", "NCPCP"}

NO_F000_VARS = {
    "APCP", "ACPCP", "NCPCP", "PRATE",
    "TMAX", "TMIN",
    "TCDC", "LCDC", "MCDC", "HCDC",
    "DSWRF", "DLWRF", "USWRF", "ULWRF", "SHTFL", "LHTFL",
}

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
    "CSNOW": "0/1",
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
    "O3MR": "kg/kg",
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
    "GFLUX": "W/m2",
    "PEVPR": "W/m2",
    "ICEC": "frac",
    "ICETK": "m",
    "ICETMP": "K",
    "LAND": "0/1",
    "CRAIN": "0/1",
    "CFRZR": "0/1",
    "CICEP": "0/1",
    "CPOZP": "%",
    "ALBDO": "%",
    "VEG": "%",
    "SOILW": "m3/m3",
    "WILT": "m3/m3",
    "WATR": "mm",
    "CNWAT": "kg/m2",
    "CWAT": "kg/m2",
    "SFCR": "m",
    "FRICV": "m/s",
    "SUNSD": "s",
    "TOZNE": "DU",
    "HINDEX": "index",
    "CWORK": "J/kg",
    "CLWMR": "kg/kg",
    "ICMR": "kg/kg",
    "RWMR": "kg/kg",
    "SNMR": "kg/kg",
    "GRLE": "kg/kg",
}

VAR_DISPLAY_NAMES = {
    "TMP": "Temperature",
    "DPT": "Dewpoint Temperature",
    "TMAX": "Max Temperature",
    "TMIN": "Min Temperature",
    "TSOIL": "Soil Temperature",
    "APTMP": "Apparent Temperature",
    "POT": "Potential Temperature",
    "PRMSL": "Mean Sea Level Pressure",
    "MSLET": "MSLP (Eta Reduction)",
    "PRES": "Pressure",
    "HGT": "Geopotential Height",
    "RH": "Relative Humidity",
    "SPFH": "Specific Humidity",
    "VVEL": "Vertical Velocity (Omega)",
    "UGRD": "Zonal Wind (U)",
    "VGRD": "Meridional Wind (V)",
    "GUST": "Wind Gust",
    "WIND": "Wind Speed",
    "WSPD": "Wind Speed",
    "APCP": "Accumulated Precipitation",
    "ACPCP": "Convective Precipitation",
    "NCPCP": "Large-Scale Precipitation",
    "PWAT": "Precipitable Water",
    "WEASD": "Snow Water Equivalent",
    "PRATE": "Precipitation Rate",
    "CSNOW": "Categorical Snow",
    "CAPE": "CAPE",
    "CIN": "Convective Inhibition (CIN)",
    "TCDC": "Total Cloud Cover",
    "LCDC": "Low Cloud Cover",
    "MCDC": "Mid Cloud Cover",
    "HCDC": "High Cloud Cover",
    "HPBL": "Planetary Boundary Layer Height",
    "VIS": "Visibility",
    "SNOD": "Snow Depth",
    "ABSV": "Absolute Vorticity",
    "O3MR": "Ozone Mixing Ratio",
    "HLCY": "Storm-Relative Helicity",
    "REFC": "Composite Reflectivity",
    "REFD": "Reflectivity",
    "LFTX": "Surface Lifted Index",
    "4LFTX": "Best 4-Layer Lifted Index",
    "DSWRF": "Downward Shortwave Radiation",
    "DLWRF": "Downward Longwave Radiation",
    "USWRF": "Upward Shortwave Radiation",
    "ULWRF": "Upward Longwave Radiation",
    "SHTFL": "Sensible Heat Flux",
    "LHTFL": "Latent Heat Flux",
    "GFLUX": "Ground Heat Flux",
    "PEVPR": "Potential Evaporation Rate",
    "ICEC": "Sea Ice Cover",
    "ICETK": "Sea Ice Thickness",
    "ICETMP": "Sea Ice Temperature",
    "LAND": "Land-Sea Mask",
    "CRAIN": "Categorical Rain",
    "CFRZR": "Categorical Freezing Rain",
    "CICEP": "Categorical Ice Pellets",
    "CPOZP": "Frozen Precip Percent",
    "ALBDO": "Surface Albedo",
    "VEG": "Vegetation Cover",
    "SOILW": "Volumetric Soil Moisture",
    "WILT": "Wilting Point",
    "WATR": "Water Runoff",
    "CNWAT": "Canopy Surface Water",
    "CWAT": "Cloud Water",
    "SFCR": "Surface Roughness",
    "FRICV": "Friction Velocity",
    "SUNSD": "Sunshine Duration",
    "TOZNE": "Total Column Ozone",
    "HINDEX": "Haines Index",
    "CWORK": "Cloud Work Function",
    "CLWMR": "Cloud Mixing Ratio",
    "ICMR": "Ice Mixing Ratio",
    "RWMR": "Rain Mixing Ratio",
    "SNMR": "Snow Mixing Ratio",
    "GRLE": "Graupel Mixing Ratio",
}

LEVEL_DISPLAY_NAMES = {
    "sfc": "Surface",
    "msl": "MSL",
    "2m": "2m",
    "10m": "10m",
    "80m": "80m",
    "100m": "100m",
    "eatm": "Column",
    "clm": "Column",
    "trop": "Tropopause",
    "maxw": "Max Wind",
    "0c": "0C Isotherm",
    "pbl": "PBL",
    "lcld": "Low Cloud",
    "mcld": "Mid Cloud",
    "hcld": "High Cloud",
    "ml180": "0-180 hPa ML",
    "ml90": "0-90 hPa ML",
    "ml255": "0-255 hPa ML",
    "srh3k": "0-3 km",
    "srh1k": "0-1 km",
    "stm6k": "0-6 km",
}

# Publication-grade horizontal colorbar with open triangular ends & anti-overlap stride
CBARN_GS = """function main(args)
unit = args
'set rgb 90 22 28 38'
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
  bar_max = xmax - 0.98
endif

ybot = ymin - 0.68
if (ybot < 0.54)
  ybot = 0.54
endif
ytop = ybot + 0.22
ymid = (ybot + ytop) / 2
ylbl = ybot - 0.06

xwid = (bar_max - bar_min) / cnum

stride = 1
fsx = 0.092
fsy = 0.104
if (cnum > 11 | xwid < 0.56)
  fsx = 0.078
  fsy = 0.090
endif
if (cnum > 15 | xwid < 0.40)
  stride = 2
  fsx = 0.082
  fsy = 0.094
endif
if (xwid < 0.24)
  stride = 3
  fsx = 0.078
  fsy = 0.090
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
    'set line 90 1 2'
    'draw line 'x1' 'ymid' 'x2' 'ybot
    'draw line 'x2' 'ybot' 'x2' 'ytop
    'draw line 'x2' 'ytop' 'x1' 'ymid
  else
    if (i = cnum & cnum >= 3)
      'set line 'col
      'draw polyf 'x1' 'ybot' 'x2' 'ymid' 'x1' 'ytop
      'set line 90 1 2'
      'draw line 'x1' 'ybot' 'x2' 'ymid
      'draw line 'x2' 'ymid' 'x1' 'ytop
      'draw line 'x1' 'ytop' 'x1' 'ybot
    else
      'set line 'col
      'draw recf 'x1' 'ybot' 'x2' 'ytop
      'set line 90 1 2'
      'draw rec 'x1' 'ybot' 'x2' 'ytop
    endif
  endif

  if (i < cnum)
    show_lbl = 0
    if (stride = 1)
      show_lbl = 1
    endif
    if (stride = 2 & (i - 2 * math_int(i / 2)) = 1)
      show_lbl = 1
    endif
    if (stride = 3 & (i - 3 * math_int(i / 3)) = 1)
      show_lbl = 1
    endif
    if (show_lbl = 1)
      'set string 90 tc 3 0'
      'set strsiz 'fsx' 'fsy
      'draw string 'x2' 'ylbl' 'hi
    endif
  endif
  i = i + 1
endwhile

if (unit != '')
  ux = bar_max + 0.10
  'set string 90 l 5 0'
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


def human_level_label(level_short: str) -> str:
    m = re.fullmatch(r"(\d+)mb", (level_short or "").strip(), re.IGNORECASE)
    if m:
        return f"{m.group(1)} hPa"
    return LEVEL_DISPLAY_NAMES.get(level_short, level_short)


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
        stripped = line.strip()
        if not stripped or stripped.startswith("*"):
            continue
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, stripped, re.IGNORECASE):
                raise ValueError(f"Blocked unsafe command on line {idx}: {stripped}")
    return script


def extract_vars_from_script(script: str):
    defined_vars = set()
    active_lines = []
    for line in script.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("*"):
            continue
        m_def = re.search(r"\bdef(?:ine)?\s+([A-Za-z0-9_]+)\s*=", stripped, re.IGNORECASE)
        if m_def:
            defined_vars.add(m_def.group(1))
            active_lines.append(stripped.split("=", 1)[1])
        else:
            active_lines.append(stripped)

    clean_script = "\n".join(active_lines)
    found = set()
    pattern = rf"\b([A-Z][A-Z0-9]{{1,8}})_([0-9]+mb|{SHORT_LEVEL_REGEX})\b"
    for match in re.finditer(pattern, clean_script):
        if match.group(0) in defined_vars:
            continue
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
    active = "\n".join(
        ln for ln in script.splitlines() if not ln.strip().startswith("*")
    )
    m_lat = re.search(r"['\"]?\s*set\s+lat\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", active, re.IGNORECASE)
    m_lon = re.search(r"['\"]?\s*set\s+lon\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", active, re.IGNORECASE)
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
    active = "\n".join(
        ln for ln in script.splitlines() if not ln.strip().startswith("*")
    )
    found = set()
    for m in re.finditer(pattern, active):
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

            if lon_lo < 0 and lon_hi >= 0:
                w_idx = np.where(lons_raw >= (lon_lo % 360.0))[0]
                e_idx = np.where(lons_raw <= (lon_hi % 360.0))[0]
                parts, lon_parts = [], []
                if len(w_idx):
                    parts.append(_to_celsius(vobj[:, i0:i1, int(w_idx[0]):int(w_idx[-1]) + 1], vobj))
                    lon_parts.append(lons_raw[int(w_idx[0]):int(w_idx[-1]) + 1] - 360.0)
                if len(e_idx):
                    parts.append(_to_celsius(vobj[:, i0:i1, int(e_idx[0]):int(e_idx[-1]) + 1], vobj))
                    lon_parts.append(lons_raw[int(e_idx[0]):int(e_idx[-1]) + 1])
                if not parts:
                    raise RuntimeError("No longitude grid points in requested domain.")
                arr = np.concatenate(parts, axis=2)
                sub_lons = np.concatenate(lon_parts)
            else:
                if lon_lo < 0:
                    j_idx = np.where((lons_raw >= (lon_lo % 360.0)) & (lons_raw <= (lon_hi % 360.0)))[0]
                    if len(j_idx) == 0:
                        raise RuntimeError("No longitude grid points in requested domain.")
                    sub_lons = lons_raw[int(j_idx[0]):int(j_idx[-1]) + 1] - 360.0
                else:
                    j_idx = np.where((lons_raw >= lon_lo) & (lons_raw <= lon_hi))[0]
                    if len(j_idx) == 0:
                        raise RuntimeError("No longitude grid points in requested domain.")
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
    if var.upper() in NO_F000_VARS and fhour == 0:
        raise RuntimeError(
            f"GFS forecast-interval field ({var}) is not available at analysis hour +000h on NOAA NOMADS. "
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
    raw_unit = raw_unit.replace("**-1", "/s").replace("**-2", "/m2").replace("**2", "2").replace("m s/s", "m/s")
    ru_low = raw_unit.lower()
    if ru_low in ("(0 - 1)", "0 - 1", "proportion", "fraction", "dimensionless"):
        raw_unit = "0-1"
    elif ru_low in ("numeric", "none", "~", "unknown"):
        raw_unit = "index"
    elif ru_low.startswith("(code table"):
        raw_unit = "code"
    elif ru_low in ("kg/m2/s", "kg m/m2/s", "kg/m2 s"):
        raw_unit = "mm/s"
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
    """Returns (grads_expr, display_unit, numpy_convert_fn) in operational meteorology units."""
    v = var.upper()
    fm = field_meta or {}

    if v in ("TMP", "DPT", "TMAX", "TMIN", "TSOIL", "APTMP", "ICETMP"):
        return f"{gname} - 273.15", "deg C", lambda x: x - 273.15
    if v in ("PRMSL", "MSLET", "PRES"):
        return f"{gname} / 100.0", "hPa", lambda x: x / 100.0
    if v == "PRATE":
        return f"{gname} * 3600.0", "mm/h", lambda x: x * 3600.0
    if v == "SPFH":
        return f"{gname} * 1000.0", "g/kg", lambda x: x * 1000.0
    if v == "ABSV":
        return f"{gname} * 100000.0", "1e-5/s", lambda x: x * 1e5
    if v == "O3MR":
        return f"{gname} * 1000000.0", "mg/kg", lambda x: x * 1e6
    if v == "VIS":
        return f"{gname} / 1000.0", "km", lambda x: x / 1000.0
    if v == "SNOD":
        return f"{gname} * 100.0", "cm", lambda x: x * 100.0
    if v == "ICEC":
        return f"{gname} * 100.0", "%", lambda x: x * 100.0
    if v in ("CLWMR", "ICMR", "RWMR", "SNMR", "GRLE"):
        return f"{gname} * 1000.0", "g/kg", lambda x: x * 1000.0
    if v in ACCUM_PRECIP_VARS:
        span = fm.get("span_hours")
        unit = f"mm/{span}h" if span else "mm"
        return gname, unit, lambda x: x
    if v in VAR_BASE_UNITS:
        return gname, VAR_BASE_UNITS[v], lambda x: x
    return gname, fm.get("raw_unit") or "SI", lambda x: x


def infer_display_unit(var: str, gname: str, script_text: str, raw_unit: str = "", field_meta: dict | None = None) -> str:
    v = var.upper()
    s = "\n".join(
        ln for ln in (script_text or "").splitlines() if not ln.strip().startswith("*")
    )
    fm = field_meta or {}
    esc = re.escape(gname)

    if v in ("TMP", "DPT", "TMAX", "TMIN", "TSOIL", "APTMP", "ICETMP"):
        return "deg C" if "273.15" in s else "K"
    if v in ("PRMSL", "MSLET", "PRES"):
        if re.search(rf"{esc}[^\n]*?/\s*100(?:\.0)?\b", s):
            return "hPa"
        return "Pa"
    if v == "HGT":
        if re.search(rf"{esc}\s*/\s*10(?:\.0)?\b", s):
            return "dam"
        return "gpm"
    if v in ("UGRD", "VGRD", "GUST", "WIND", "WSPD"):
        if re.search(rf"(?:{esc}|mag\([^\n]*{esc})[^\n]*?\*\s*1\.94", s) or re.search(r"\*\s*1\.9438", s):
            return "kt"
        if re.search(rf"(?:{esc}|mag\([^\n]*{esc})[^\n]*?\*\s*3\.6\b", s):
            return "km/h"
        return "m/s"
    if v == "SPFH" and re.search(rf"{esc}[^\n]*?\*\s*1000(?:\.0)?\b", s):
        return "g/kg"
    if v == "PRATE" and re.search(rf"{esc}[^\n]*?\*\s*3600(?:\.0)?\b", s):
        return "mm/h"
    if v == "ABSV" and re.search(rf"{esc}[^\n]*?\*\s*(?:1e5|100000(?:\.0)?)\b", s, re.IGNORECASE):
        return "1e-5/s"
    if v == "O3MR" and re.search(rf"{esc}[^\n]*?\*\s*(?:1e6|1000000(?:\.0)?)\b", s, re.IGNORECASE):
        return "mg/kg"
    if v == "VIS" and re.search(rf"{esc}[^\n]*?/\s*1000(?:\.0)?\b", s):
        return "km"
    if v == "SNOD" and re.search(rf"{esc}[^\n]*?\*\s*100(?:\.0)?\b", s):
        return "cm"
    if v == "ICEC":
        if re.search(rf"{esc}[^\n]*?\*\s*100(?:\.0)?\b", s):
            return "%"
        return "0-1"
    if v in ("CLWMR", "ICMR", "RWMR", "SNMR", "GRLE") and re.search(rf"{esc}[^\n]*?\*\s*1000(?:\.0)?\b", s):
        return "g/kg"
    if v in ACCUM_PRECIP_VARS:
        span = fm.get("span_hours")
        return f"mm/{span}h" if span else "mm"
    if v in VAR_BASE_UNITS:
        return VAR_BASE_UNITS[v]
    return raw_unit or "SI"


def convert_point_value(var: str, unit: str, val: float) -> float:
    """Ensures point-probe values match the exact unit rendered on the map."""
    v = var.upper()
    if v in ("TMP", "DPT", "TMAX", "TMIN", "TSOIL", "APTMP", "ICETMP") and unit == "deg C":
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
    if v == "O3MR" and unit == "mg/kg":
        return val * 1e6
    if v == "VIS" and unit == "km":
        return val / 1000.0
    if v == "SNOD" and unit == "cm":
        return val * 100.0
    if v == "ICEC" and unit == "%":
        return val * 100.0
    if v in ("CLWMR", "ICMR", "RWMR", "SNMR", "GRLE") and unit == "g/kg":
        return val * 1000.0
    return val


# =============================================================================
# WORLD-CLASS DATA-DRIVEN METEOROLOGICAL COLOR ENGINE
# =============================================================================

COLOR_RAMPS = {
    "hgt": [
        (58, 22, 118), (68, 52, 178), (32, 102, 212), (48, 162, 238),
        (110, 212, 235), (145, 228, 185), (125, 210, 110), (218, 232, 92),
        (252, 206, 68), (250, 142, 42), (228, 66, 40), (168, 22, 48), (112, 12, 58),
    ],
    "thermal": [
        (65, 10, 120), (98, 32, 178), (42, 68, 208), (28, 128, 238),
        (92, 192, 252), (182, 235, 250), (165, 232, 168), (85, 200, 95),
        (215, 232, 78), (255, 205, 52), (250, 132, 28), (222, 45, 32), (145, 10, 42),
    ],
    "diverging_bwr": [
        (42, 18, 130), (28, 68, 198), (58, 132, 235), (128, 192, 250),
        (202, 230, 254), (249, 250, 252), (254, 232, 194), (252, 184, 112),
        (242, 118, 56), (212, 46, 36), (142, 14, 28),
    ],
    "diverging_rwb": [
        (135, 12, 65), (205, 32, 36), (242, 102, 38), (254, 178, 72),
        (255, 232, 168), (249, 250, 252), (202, 232, 254), (132, 192, 248),
        (62, 132, 232), (30, 72, 192), (35, 25, 130),
    ],
    "precip": [
        (255, 255, 255), (218, 243, 255), (162, 218, 255), (96, 174, 250),
        (38, 118, 232), (42, 178, 92), (136, 216, 72), (252, 228, 52),
        (250, 148, 24), (228, 48, 36), (182, 22, 86), (138, 20, 172), (82, 12, 118),
    ],
    "snow": [
        (255, 255, 255), (224, 242, 254), (172, 218, 254), (108, 172, 250),
        (52, 112, 236), (78, 74, 226), (124, 58, 232), (168, 76, 238),
        (194, 38, 196), (156, 22, 88), (96, 12, 54),
    ],
    "rh": [
        (244, 224, 182), (250, 242, 212), (228, 246, 210), (178, 234, 182),
        (118, 212, 164), (62, 182, 160), (32, 144, 172), (22, 100, 168), (18, 56, 136),
    ],
    "dpt": [
        (152, 102, 58), (194, 152, 102), (230, 204, 158), (244, 236, 204),
        (214, 245, 204), (152, 224, 144), (82, 192, 96), (34, 158, 94),
        (22, 136, 138), (32, 110, 186), (94, 72, 194), (152, 42, 172),
    ],
    "cloud": [
        (255, 255, 255), (236, 242, 250), (206, 218, 232), (172, 188, 208),
        (134, 154, 178), (98, 118, 144), (62, 78, 102),
    ],
    "cape": [
        (255, 255, 255), (224, 248, 218), (160, 234, 140), (242, 238, 98),
        (255, 188, 52), (248, 120, 28), (224, 44, 30), (176, 20, 96), (118, 14, 148),
    ],
    "cin": [
        (78, 18, 118), (118, 38, 166), (68, 86, 196), (86, 146, 226),
        (148, 196, 246), (206, 232, 252), (236, 246, 255), (255, 255, 255),
    ],
    "wind": [
        (255, 255, 255), (214, 240, 255), (140, 208, 250), (62, 156, 234),
        (56, 188, 128), (186, 226, 70), (254, 220, 50), (252, 142, 24),
        (226, 48, 32), (178, 22, 116), (116, 16, 156),
    ],
    "mslp": [
        (82, 18, 138), (54, 48, 196), (32, 110, 230), (96, 178, 250),
        (178, 224, 254), (240, 248, 242), (254, 242, 188), (254, 198, 102),
        (244, 134, 52), (212, 62, 36), (150, 18, 32),
    ],
    "refl": [
        (255, 255, 255), (160, 235, 255), (65, 195, 250), (25, 130, 230),
        (45, 215, 75), (20, 165, 45), (250, 235, 45), (245, 155, 20),
        (230, 35, 25), (175, 15, 35), (220, 50, 220), (140, 25, 180),
    ],
    "pwat": [
        (244, 234, 212), (224, 244, 212), (172, 230, 184), (112, 208, 164),
        (52, 178, 160), (28, 144, 186), (34, 98, 204), (76, 64, 190),
        (134, 44, 174), (188, 34, 134), (128, 14, 78),
    ],
    "vort": [
        (56, 114, 218), (156, 204, 248), (248, 249, 251), (255, 238, 162),
        (255, 192, 82), (250, 128, 38), (224, 52, 30), (174, 20, 68), (114, 14, 112),
    ],
    "vis": [
        (162, 18, 30), (224, 62, 34), (250, 148, 44), (255, 220, 96),
        (220, 240, 168), (214, 240, 252), (242, 250, 255), (255, 255, 255),
    ],
    "rad": [
        (244, 248, 252), (218, 236, 255), (172, 222, 245), (182, 234, 164),
        (250, 234, 92), (255, 178, 44), (244, 102, 26), (204, 34, 30), (138, 14, 36),
    ],
    "ice": [
        (255, 255, 255), (214, 240, 255), (162, 220, 252), (98, 186, 246),
        (46, 142, 228), (30, 96, 198), (44, 58, 168), (88, 36, 152),
        (142, 32, 148), (196, 48, 164), (232, 118, 206), (248, 210, 242),
    ],
    "landmask": [
        (214, 234, 250), (212, 224, 192),
    ],
    "soilw": [
        (228, 204, 158), (216, 194, 134), (196, 214, 142), (144, 208, 136),
        (82, 190, 148), (42, 156, 174), (28, 114, 186), (24, 68, 156), (48, 36, 128),
    ],
}

# 0 deg C is ALWAYS the crisp transition between icy blue (<0) and fresh green (>0)
TEMP_PHYSICAL_ANCHORS = [
    (-44.0, (55, 0, 95)),
    (-32.0, (98, 18, 162)),
    (-22.0, (52, 42, 198)),
    (-14.0, (18, 86, 224)),
    (-7.0,  (48, 152, 248)),
    (-1.5,  (162, 222, 255)),
    (-0.1,  (214, 242, 255)),
    (0.1,   (212, 246, 212)),
    (4.0,   (144, 224, 142)),
    (10.0,  (64, 188, 80)),
    (16.0,  (188, 226, 68)),
    (22.0,  (255, 230, 56)),
    (28.0,  (254, 162, 28)),
    (34.0,  (234, 68, 28)),
    (40.0,  (178, 14, 42)),
    (48.0,  (102, 0, 58)),
]


def _interp_rgb_ramp(ramp: list[tuple[int, int, int]], n_colors: int) -> list[tuple[int, int, int]]:
    if n_colors <= 1:
        return [ramp[0]]
    if len(ramp) == n_colors:
        return list(ramp)
    out = []
    max_idx = len(ramp) - 1
    for i in range(n_colors):
        pos = (i / (n_colors - 1)) * max_idx
        lo = int(math.floor(pos))
        hi = min(max_idx, lo + 1)
        frac = pos - lo
        r = int(round(ramp[lo][0] * (1 - frac) + ramp[hi][0] * frac))
        g = int(round(ramp[lo][1] * (1 - frac) + ramp[hi][1] * frac))
        b = int(round(ramp[lo][2] * (1 - frac) + ramp[hi][2] * frac))
        out.append((r, g, b))
    return out


def _temp_c_to_rgb(temp_c: float) -> tuple[int, int, int]:
    anchors = TEMP_PHYSICAL_ANCHORS
    if temp_c <= anchors[0][0]:
        return anchors[0][1]
    if temp_c >= anchors[-1][0]:
        return anchors[-1][1]
    for i in range(len(anchors) - 1):
        t0, c0 = anchors[i]
        t1, c1 = anchors[i + 1]
        if t0 <= temp_c <= t1:
            frac = (temp_c - t0) / max(1e-6, (t1 - t0))
            return (
                int(round(c0[0] * (1 - frac) + c1[0] * frac)),
                int(round(c0[1] * (1 - frac) + c1[1] * frac)),
                int(round(c0[2] * (1 - frac) + c1[2] * frac)),
            )
    return anchors[-1][1]


def _fmt_num(x: float) -> str:
    if abs(x) < 1e-12:
        return "0"
    if abs(x - round(x)) < 1e-6 and abs(x) >= 0.5:
        return str(int(round(x)))
    ax = abs(x)
    if ax >= 100.0:
        return f"{x:.1f}".rstrip("0").rstrip(".")
    if ax >= 1.0:
        return f"{x:.2f}".rstrip("0").rstrip(".")
    if ax >= 0.01:
        return f"{x:.3f}".rstrip("0").rstrip(".")
    return f"{x:.3g}"


def _choose_nice_step(span: float, target_bins: int = 11, candidates=None) -> float:
    if span <= 0:
        return 1.0
    raw = span / max(4, target_bins)
    if candidates:
        for c in candidates:
            if span / float(c) <= target_bins + 2:
                return float(c)
        return float(candidates[-1])
    exp = math.floor(math.log10(raw))
    base = 10.0 ** exp
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * base
        if span / step <= target_bins + 2:
            return step
    return 10.0 * base


def _build_adaptive_linear_levels(
    lo_val: float,
    hi_val: float,
    target_bins: int = 11,
    max_levels: int = 14,
    min_levels: int = 6,
    candidates=None,
    clamp_zero: bool = False,
) -> list[float]:
    span = max(1e-9, hi_val - lo_val)
    step = _choose_nice_step(span, target_bins=target_bins, candidates=candidates)

    def _make(st):
        lo = math.floor(lo_val / st) * st
        hi = math.ceil(hi_val / st) * st
        if clamp_zero and lo_val >= 0.0 and lo < 0.0:
            lo = 0.0
        n = int(round((hi - lo) / st))
        return [round(lo + i * st, 8) for i in range(n + 1)]

    clevs = _make(step)
    guard = 0
    while len(clevs) > max_levels and guard < 12:
        guard += 1
        if candidates:
            bigger = [float(c) for c in candidates if float(c) > step + 1e-12]
            step = bigger[0] if bigger else step * 2.0
        else:
            step *= 2.0
        clevs = _make(step)

    guard = 0
    while len(clevs) < min_levels and guard < 6:
        guard += 1
        lo = clevs[0] - step
        hi = clevs[-1] + step
        if clamp_zero and lo_val >= 0.0 and lo < 0.0:
            lo = 0.0
        n = int(round((hi - lo) / step))
        clevs = [round(lo + i * step, 8) for i in range(n + 1)]

    return clevs


def _build_symmetric_levels(lim: float, target_half: int = 5, candidates=None) -> list[float]:
    lim = max(1e-6, abs(lim))
    step = _choose_nice_step(2.0 * lim, target_bins=2 * target_half, candidates=candidates)
    half_n = max(3, min(6, int(math.ceil(lim / step))))
    return [round(i * step, 8) for i in range(-half_n, half_n + 1) if i != 0]


def _pressure_mb_from_level(level_short: str):
    m = re.fullmatch(r"(\d+)mb", (level_short or "").strip(), re.IGNORECASE)
    return int(m.group(1)) if m else None


def _build_grads_palette_block(
    levels: list[float],
    colors: list[tuple[int, int, int]],
    start_idx: int = 20,
) -> str:
    # Guarantee strictly increasing unique levels and safe color indices (20..39)
    clean_levels = []
    for lv in sorted(float(x) for x in levels):
        if not clean_levels or (lv - clean_levels[-1]) > 1e-12:
            clean_levels.append(lv)
    if not clean_levels:
        clean_levels = [0.0, 1.0]
    if len(clean_levels) > 16:
        idx_pick = np.linspace(0, len(clean_levels) - 1, 15).round().astype(int)
        clean_levels = [clean_levels[i] for i in sorted(set(idx_pick))]

    need_colors = len(clean_levels) + 1
    if len(colors) != need_colors:
        colors = _interp_rgb_ramp(colors, need_colors)

    lines = []
    ccols = []
    for idx, (r, g, b) in enumerate(colors):
        cnum = start_idx + idx
        lines.append(f"'set rgb {cnum} {r:3d} {g:3d} {b:3d}'")
        ccols.append(str(cnum))
    clev_str = " ".join(_fmt_num(lv) for lv in clean_levels)
    ccol_str = " ".join(ccols)
    lines.append(f"'set clevs {clev_str}'")
    lines.append(f"'set ccols {ccol_str}'")
    return "\n".join(lines)


def _extract_domain_valid_array(
    arr: np.ndarray,
    lats: np.ndarray | None,
    lons: np.ndarray | None,
    domain: dict,
    conv_fn,
) -> np.ndarray:
    valid_mask = np.isfinite(arr) & (np.abs(arr + 9999.0) > 1.0)
    if lats is not None and lons is not None and arr.shape == (len(lats), len(lons)):
        lat_m = (lats >= domain["lat_min"]) & (lats <= domain["lat_max"])
        lon_m = (lons >= domain["lon_min"]) & (lons <= domain["lon_max"])
        if np.any(lat_m) and np.any(lon_m):
            sub_arr = arr[np.ix_(lat_m, lon_m)]
            sub_valid = valid_mask[np.ix_(lat_m, lon_m)]
            vals = sub_arr[sub_valid]
            if vals.size >= 4:
                return conv_fn(vals.astype(np.float64))
    vals = arr[valid_mask]
    return conv_fn(vals.astype(np.float64)) if vals.size > 0 else np.array([], dtype=np.float64)


def compute_smart_palette(
    var: str,
    level_short: str,
    requested_palette: str,
    valid_vals: np.ndarray,
) -> tuple[str, list[float], str]:
    """
    Universal data-driven meteorological shading engine for all GFS variables.
    Guarantees physically meaningful, non-saturated, non-blank, strictly increasing
    levels & RGB palettes adapted to BOTH the variable physics AND actual domain stats.
    """
    v = (var or "").upper()
    req = (requested_palette or "auto").strip().lower()
    pmb = _pressure_mb_from_level(level_short)

    has_data = valid_vals.size >= 4
    if has_data:
        vmin = float(np.min(valid_vals))
        vmax = float(np.max(valid_vals))
        p01, p02, p50, p98, p99 = [float(x) for x in np.percentile(valid_vals, [1, 2, 50, 98, 99])]
        p995 = float(np.percentile(valid_vals, 99.5))
        abs_p985 = float(np.percentile(np.abs(valid_vals), 98.5))
    else:
        vmin = vmax = p01 = p02 = p50 = p98 = p99 = p995 = abs_p985 = 0.0

    # Effective spread prevents sparse fields (<1% active pixels) from collapsing to "Uniform Field"
    use_lo, use_hi = (p01, p99) if (has_data and (p99 - p01) > 1e-9) else (vmin, vmax)
    eff_span = max(0.0, use_hi - use_lo)

    # --- 1. BINARY / CATEGORICAL FIELDS (CSNOW, CRAIN, CFRZR, CICEP, LAND) ---
    if v in ("CSNOW", "CRAIN", "CFRZR", "CICEP"):
        clevs = [0.5]
        colors = [(242, 246, 250), (52, 112, 236)]
        note = "0 = No | 1 = Yes" if (not has_data or vmax >= 0.5) else "None in Domain (All 0)"
        return _build_grads_palette_block(clevs, colors), clevs, note

    if v == "LAND":
        clevs = [0.5]
        colors = COLOR_RAMPS["landmask"]
        return _build_grads_palette_block(clevs, colors), clevs, "0 = Water | 1 = Land"

    # --- 1b. SEA ICE COVER (ICEC in %, 0-100) & ICE THICKNESS (ICETK, m) ---
    if v == "ICEC":
        clevs = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
        if has_data and vmax < 1.0:
            note = "No Sea Ice Cover (<1%)"
        else:
            note = "Open Water/Land <1%"
        colors = _interp_rgb_ramp(COLOR_RAMPS["ice"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    if v == "ICETK":
        if has_data and vmax < 0.05:
            clevs = [0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
            note = "No Significant Sea Ice"
        elif has_data and vmax <= 1.5:
            clevs = [0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.2, 1.5]
            note = ""
        else:
            clevs = [0.1, 0.25, 0.5, 0.8, 1.2, 1.6, 2.0, 2.5, 3.2, 4.0]
            note = ""
        colors = _interp_rgb_ramp(COLOR_RAMPS["ice"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    # --- 2. VERTICAL VELOCITY (OMEGA, Pa/s): Symmetric 6-tier scale around 0 ---
    if v == "VVEL":
        if not has_data or abs_p985 <= 0.06:
            clevs = [-0.08, -0.05, -0.03, -0.015, -0.005, 0.005, 0.015, 0.03, 0.05, 0.08]
        elif abs_p985 <= 0.18:
            clevs = [-0.20, -0.12, -0.07, -0.04, -0.015, 0.015, 0.04, 0.07, 0.12, 0.20]
        elif abs_p985 <= 0.42:
            clevs = [-0.45, -0.30, -0.18, -0.10, -0.04, 0.04, 0.10, 0.18, 0.30, 0.45]
        elif abs_p985 <= 0.95:
            clevs = [-1.0, -0.65, -0.40, -0.20, -0.07, 0.07, 0.20, 0.40, 0.65, 1.0]
        elif abs_p985 <= 1.85:
            clevs = [-2.0, -1.2, -0.70, -0.35, -0.12, 0.12, 0.35, 0.70, 1.2, 2.0]
        else:
            clevs = [-3.5, -2.2, -1.3, -0.7, -0.25, 0.25, 0.7, 1.3, 2.2, 3.5]
        colors = _interp_rgb_ramp(COLOR_RAMPS["diverging_bwr"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, "<0 Ascent | >0 Subsidence"

    # --- 3. GEOPOTENTIAL HEIGHT (HGT, gpm) & PBL HEIGHT (HPBL, m) ---
    if v == "HGT":
        is_alt = (level_short or "").lower() in ("sfc", "0c", "trop")
        if has_data and eff_span > 1.0:
            clevs = _build_adaptive_linear_levels(
                use_lo,
                use_hi,
                target_bins=12,
                max_levels=14,
                min_levels=6,
                candidates=[10, 20, 30, 40, 50, 60, 80, 100, 120, 160, 200, 250, 300, 400, 500, 600, 800, 1000],
                clamp_zero=is_alt,
            )
        else:
            clevs = [5040, 5100, 5160, 5220, 5280, 5340, 5400, 5460, 5520, 5580, 5640, 5700, 5760, 5820]
        colors = _interp_rgb_ramp(COLOR_RAMPS["hgt"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    if v == "HPBL":
        if has_data and eff_span > 20.0:
            clevs = _build_adaptive_linear_levels(
                max(0.0, use_lo),
                use_hi,
                target_bins=11,
                max_levels=13,
                min_levels=6,
                candidates=[50, 100, 150, 200, 250, 300, 400, 500],
                clamp_zero=True,
            )
        else:
            clevs = [100, 250, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000]
        colors = _interp_rgb_ramp(COLOR_RAMPS["hgt"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    # --- 4. TEMPERATURE (TMP, TMAX, TMIN, APTMP, TSOIL in deg C) & POTENTIAL TEMP (POT in K) ---
    if v in ("TMP", "TMAX", "TMIN", "APTMP", "TSOIL", "ICETMP"):
        is_surface_or_low = (pmb is None) or (pmb >= 700)
        if has_data and eff_span > 0.05:
            clevs = _build_adaptive_linear_levels(
                use_lo,
                use_hi,
                target_bins=12,
                max_levels=14,
                min_levels=6,
                candidates=[0.5, 1, 2, 3, 4, 5, 6, 8, 10],
                clamp_zero=False,
            )
        else:
            if pmb is not None and pmb <= 350:
                clevs = [-72, -68, -64, -60, -56, -52, -48, -44, -40, -36, -32]
            elif pmb is not None and pmb <= 600:
                clevs = [-44, -40, -36, -32, -28, -24, -20, -16, -12, -8, -4]
            else:
                clevs = [-20, -16, -12, -8, -4, 0, 4, 8, 12, 16, 20, 24, 28, 32]

        if is_surface_or_low:
            mids = [clevs[0] - (clevs[1] - clevs[0]) * 0.6]
            for i in range(len(clevs) - 1):
                mids.append(0.5 * (clevs[i] + clevs[i + 1]))
            mids.append(clevs[-1] + (clevs[-1] - clevs[-2]) * 0.6)
            colors = [_temp_c_to_rgb(m) for m in mids]
        else:
            colors = _interp_rgb_ramp(COLOR_RAMPS["thermal"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    if v == "POT":
        if has_data and eff_span > 0.5:
            clevs = _build_adaptive_linear_levels(
                use_lo,
                use_hi,
                target_bins=12,
                max_levels=14,
                min_levels=6,
                candidates=[1, 2, 3, 4, 5, 8, 10, 15, 20, 25, 50],
                clamp_zero=False,
            )
        else:
            clevs = [270, 276, 282, 288, 294, 300, 306, 312, 318, 324, 330]
        colors = _interp_rgb_ramp(COLOR_RAMPS["thermal"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    # --- 5. DEWPOINT (DPT, deg C) ---
    if v == "DPT":
        if has_data and eff_span > 0.2:
            clevs = _build_adaptive_linear_levels(
                use_lo,
                use_hi,
                target_bins=12,
                max_levels=14,
                min_levels=6,
                candidates=[0.5, 1, 2, 3, 4, 5, 6, 8, 10],
                clamp_zero=False,
            )
        else:
            clevs = [-20, -15, -10, -5, 0, 4, 8, 12, 16, 20, 24]
        colors = _interp_rgb_ramp(COLOR_RAMPS["dpt"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    # --- 6. PRECIPITATION (APCP/ACPCP/NCPCP mm & PRATE mm/h) ---
    if v in ACCUM_PRECIP_VARS:
        note = ""
        if has_data and vmax < 0.1:
            clevs = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 7, 10, 15]
            note = "Dry / Trace Precip"
        elif has_data and p995 <= 3.0:
            clevs = [0.05, 0.1, 0.25, 0.5, 0.8, 1.2, 1.8, 2.5, 4, 6]
        elif has_data and p995 <= 12.0:
            clevs = [0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 18, 25]
        elif has_data and p995 <= 45.0:
            clevs = [0.1, 0.5, 1, 2, 4, 7, 10, 15, 25, 40, 60]
        elif has_data and p995 <= 120.0:
            clevs = [0.1, 0.5, 1, 2, 5, 10, 15, 25, 40, 60, 85, 120]
        else:
            clevs = [1, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300]
        colors = _interp_rgb_ramp(COLOR_RAMPS["precip"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    if v == "PRATE":
        note = ""
        if has_data and vmax < 0.05:
            clevs = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 7, 12, 20]
            note = "Dry / No Active Precip"
        elif has_data and p995 <= 1.5:
            clevs = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.5, 4.0]
        elif has_data and p995 <= 5.0:
            clevs = [0.05, 0.1, 0.25, 0.5, 1, 2, 3.5, 5, 8, 12, 20]
        else:
            clevs = [0.1, 0.3, 0.6, 1, 2, 4, 7, 12, 20, 35, 50]
        colors = _interp_rgb_ramp(COLOR_RAMPS["precip"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    # --- 7. PRESSURE (PRMSL, MSLET, PRES in hPa) ---
    if v in ("PRMSL", "MSLET", "PRES"):
        if has_data and (p99 - p01) > 1.0:
            cands = [2, 4, 6, 8, 10] if v in ("PRMSL", "MSLET") else [5, 10, 15, 20, 25, 40, 50, 75, 100]
            clevs = _build_adaptive_linear_levels(
                p01,
                p99,
                target_bins=12,
                max_levels=14,
                min_levels=6,
                candidates=cands,
                clamp_zero=True,
            )
        else:
            clevs = [972, 980, 988, 996, 1000, 1004, 1008, 1012, 1016, 1020, 1024, 1032]
        colors = _interp_rgb_ramp(COLOR_RAMPS["mslp"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    # --- 8. WIND SPEED & GUSTS (m/s): Data-driven 5-tier scale ---
    if v in ("WIND", "WSPD", "GUST"):
        if not has_data:
            if pmb is not None and pmb <= 400:
                clevs = [15, 20, 25, 30, 40, 50, 60, 70, 80, 95]
            else:
                clevs = [4, 7, 10, 14, 18, 22, 26, 32, 38, 45]
        elif p99 <= 7.0:
            clevs = [0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12]
        elif p99 <= 15.0:
            clevs = [2, 4, 6, 8, 10, 12, 15, 18, 22, 26]
        elif p99 <= 32.0:
            clevs = [4, 7, 10, 14, 18, 22, 26, 32, 38, 45]
        elif p99 <= 65.0:
            clevs = [10, 15, 20, 25, 32, 40, 48, 56, 65, 75]
        else:
            clevs = [15, 25, 35, 45, 55, 65, 75, 85, 100, 115]
        colors = _interp_rgb_ramp(COLOR_RAMPS["wind"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    # --- 9. WIND COMPONENTS (UGRD / VGRD, m/s): Symmetric diverging ---
    if v in ("UGRD", "VGRD"):
        if has_data and abs_p985 <= 5.5:
            clevs = [-6, -4.5, -3, -2, -1, 1, 2, 3, 4.5, 6]
        elif has_data and abs_p985 <= 14.0:
            clevs = [-16, -12, -8, -4, -1.5, 1.5, 4, 8, 12, 16]
        elif has_data and abs_p985 <= 32.0:
            clevs = [-35, -25, -15, -8, -3, 3, 8, 15, 25, 35]
        elif has_data and abs_p985 <= 65.0:
            clevs = [-70, -50, -35, -20, -8, 8, 20, 35, 50, 70]
        else:
            clevs = [-100, -75, -55, -35, -15, 15, 35, 55, 75, 100]
        colors = _interp_rgb_ramp(COLOR_RAMPS["diverging_bwr"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    # --- 10. SNOW DEPTH (cm) & SWE (mm) ---
    if v == "SNOD":
        note = ""
        if has_data and vmax < 0.5:
            clevs = [0.5, 1, 2, 5, 10, 15, 25, 40, 60, 100]
            note = "No Snow Cover"
        elif has_data and p995 <= 30.0:
            clevs = [0.5, 1, 2, 5, 10, 15, 25, 40, 60, 100]
        elif has_data and p995 <= 120.0:
            clevs = [1, 3, 5, 10, 20, 35, 50, 75, 100, 150]
        else:
            clevs = [5, 15, 30, 50, 80, 120, 175, 240, 320, 420]
        colors = _interp_rgb_ramp(COLOR_RAMPS["snow"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    if v == "WEASD":
        note = ""
        if has_data and vmax < 0.5:
            clevs = [0.5, 1, 3, 6, 12, 20, 35, 50, 75, 100]
            note = "No Snowpack SWE"
        elif has_data and p995 <= 25.0:
            clevs = [0.2, 0.5, 1, 2, 4, 7, 10, 15, 25, 40]
        elif has_data and p995 <= 150.0:
            clevs = [1, 3, 6, 12, 20, 35, 50, 75, 100, 150]
        else:
            clevs = [5, 15, 30, 60, 100, 150, 225, 300, 400, 550]
        colors = _interp_rgb_ramp(COLOR_RAMPS["snow"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    # --- 11. HUMIDITY, CLOUD, PWAT, SPFH, OZONE ---
    if v == "RH":
        clevs = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
        colors = _interp_rgb_ramp(COLOR_RAMPS["rh"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    if v in ("TCDC", "LCDC", "MCDC", "HCDC"):
        note = "Clear Sky" if (has_data and vmax < 5.0) else ""
        clevs = [10, 25, 40, 55, 70, 85, 95]
        colors = _interp_rgb_ramp(COLOR_RAMPS["cloud"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    if v == "PWAT":
        if has_data and p99 <= 24.0:
            clevs = [2, 4, 6, 9, 12, 15, 18, 22, 26, 32]
        elif has_data and p99 <= 55.0:
            clevs = [5, 10, 15, 20, 25, 30, 35, 42, 50, 60]
        else:
            clevs = [10, 18, 26, 34, 42, 50, 58, 66, 74, 82]
        colors = _interp_rgb_ramp(COLOR_RAMPS["pwat"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    if v == "SPFH":
        if has_data and use_hi < 0.35 and eff_span > 1e-5:
            clevs = _build_adaptive_linear_levels(max(0.0, use_lo), use_hi, target_bins=9, max_levels=11, min_levels=5, clamp_zero=True)
        elif has_data and p99 < 1.8:
            clevs = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.4, 2.0]
        elif has_data and p99 < 5.5:
            clevs = [0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.5, 7.0]
        else:
            clevs = [1, 2, 4, 6, 8, 10, 13, 16, 20, 24]
        colors = _interp_rgb_ramp(COLOR_RAMPS["pwat"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    if v == "O3MR":
        if has_data and eff_span > 1e-4:
            clevs = _build_adaptive_linear_levels(max(0.0, use_lo), use_hi, target_bins=10, max_levels=12, min_levels=5, clamp_zero=True)
        else:
            clevs = [0.1, 0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 7.5, 10.0, 13.0]
        colors = _interp_rgb_ramp(COLOR_RAMPS["hgt"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    # --- 12. CONVECTIVE & SEVERE ---
    if v == "CAPE":
        note = ""
        if has_data and vmax < 5.0:
            clevs = [10, 25, 50, 100, 200, 350, 500, 750]
            note = "No Convective Instability"
        elif has_data and p995 <= 180.0:
            clevs = [5, 15, 30, 50, 75, 110, 160, 240]
        elif has_data and p995 <= 650.0:
            clevs = [25, 75, 150, 250, 400, 600, 900, 1200]
        elif has_data and p995 <= 2200.0:
            clevs = [100, 250, 500, 800, 1200, 1600, 2100, 2800]
        else:
            clevs = [100, 300, 600, 1000, 1500, 2200, 3000, 4000, 5000]
        colors = _interp_rgb_ramp(COLOR_RAMPS["cape"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    if v == "CIN":
        note = ""
        if has_data and abs(vmin) < 2.0:
            clevs = [-100, -75, -50, -30, -15, -5, -1]
            note = "Negligible CIN"
        elif has_data and abs(p01) <= 65.0:
            clevs = [-70, -50, -35, -22, -12, -5, -1]
        elif has_data and abs(p01) <= 220.0:
            clevs = [-220, -160, -110, -70, -40, -20, -5]
        else:
            clevs = [-450, -350, -250, -175, -120, -70, -30, -10]
        colors = _interp_rgb_ramp(COLOR_RAMPS["cin"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    if v in ("REFC", "REFD"):
        note = "No Significant Echo (<5 dBZ)" if (has_data and vmax < 5.0) else ""
        if has_data and vmax > 55.0:
            clevs = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65]
        else:
            clevs = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55]
        colors = _interp_rgb_ramp(COLOR_RAMPS["refl"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    if v in ("LFTX", "4LFTX"):
        if has_data and p99 > 12.0 and p01 >= -2.0:
            clevs = [-4, -2, 0, 2, 4, 7, 10, 14, 18, 22]
            colors = _interp_rgb_ramp(COLOR_RAMPS["diverging_rwb"][3:], len(clevs) + 1)
        else:
            clevs = [-8, -6, -4, -2, 0, 2, 4, 6, 8]
            colors = _interp_rgb_ramp(COLOR_RAMPS["diverging_rwb"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, "<0 Unstable | >0 Stable"

    if v == "HLCY":
        if has_data and p01 < -50.0 and abs(p01) > 0.6 * max(1.0, p99):
            lim = max(150.0, abs_p985)
            clevs = _build_symmetric_levels(lim, target_half=5, candidates=[25, 50, 75, 100, 150])
            colors = _interp_rgb_ramp(COLOR_RAMPS["diverging_bwr"], len(clevs) + 1)
        elif has_data and p99 <= 150.0:
            clevs = [10, 25, 45, 70, 100, 140, 190, 250]
            colors = _interp_rgb_ramp(COLOR_RAMPS["cape"], len(clevs) + 1)
        else:
            clevs = [50, 100, 150, 200, 300, 400, 500, 700]
            colors = _interp_rgb_ramp(COLOR_RAMPS["cape"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    if v == "ABSV":
        if has_data and p01 < -4.0 and p99 > 4.0 and min(abs(p01), abs(p99)) > 0.35 * max(abs(p01), abs(p99)):
            clevs = [-24, -18, -12, -8, -4, 4, 8, 12, 18, 24]
            colors = _interp_rgb_ramp(COLOR_RAMPS["diverging_bwr"], len(clevs) + 1)
        elif has_data and p50 < 0.0:
            clevs = [-34, -26, -20, -16, -12, -8, -4, 0, 4]
            colors = _interp_rgb_ramp(list(reversed(COLOR_RAMPS["vort"])), len(clevs) + 1)
        else:
            clevs = [-4, 0, 4, 8, 12, 16, 20, 26, 34]
            colors = _interp_rgb_ramp(COLOR_RAMPS["vort"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    if v == "VIS":
        note = "Good Visibility (>15 km)" if (has_data and p01 >= 15.0) else ""
        clevs = [0.2, 0.5, 1, 2, 4, 7, 10, 15, 20]
        colors = _interp_rgb_ramp(COLOR_RAMPS["vis"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    # --- 13. RADIATION & SURFACE HEAT FLUXES (W/m2) ---
    if v in ("DSWRF", "USWRF"):
        note = ""
        if has_data and vmax <= 2.0:
            clevs = [0.5, 1, 2, 5, 10, 20, 40, 80]
            note = "Nighttime / Near-Zero Solar"
        elif has_data and vmax <= 30.0:
            clevs = [0.5, 1, 2, 4, 7, 10, 15, 20, 30]
            note = "Low Sun / Dawn-Dusk"
        elif has_data and vmax <= 120.0:
            clevs = [5, 12, 20, 35, 50, 70, 90, 110, 130]
        elif has_data and vmax <= 300.0:
            clevs = [15, 35, 60, 90, 125, 165, 210, 260, 320]
        elif has_data and vmax <= 600.0:
            clevs = [30, 75, 125, 180, 240, 320, 400, 500, 600]
        else:
            clevs = [50, 150, 250, 350, 450, 550, 700, 850, 1000]
        colors = _interp_rgb_ramp(COLOR_RAMPS["rad"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    if v in ("DLWRF", "ULWRF"):
        if has_data and eff_span > 5.0:
            clevs = _build_adaptive_linear_levels(
                max(0.0, use_lo),
                use_hi,
                target_bins=10,
                max_levels=13,
                min_levels=6,
                candidates=[10, 20, 25, 30, 40, 50],
                clamp_zero=True,
            )
        else:
            clevs = [160, 200, 240, 280, 320, 360, 400, 440, 480]
        colors = _interp_rgb_ramp(COLOR_RAMPS["rad"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    if v in ("ALBDO", "VEG", "CPOZP"):
        clevs = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
        rk = "ice" if v == "ALBDO" else ("rh" if v == "VEG" else "snow")
        colors = _interp_rgb_ramp(COLOR_RAMPS[rk], len(clevs) + 1)
        note = "All Zero in Domain" if (has_data and vmax < 1.0) else ""
        return _build_grads_palette_block(clevs, colors), clevs, note

    if v in ("SOILW", "WILT"):
        clevs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
        colors = _interp_rgb_ramp(COLOR_RAMPS["soilw"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    if v == "TOZNE":
        if has_data and eff_span > 10.0:
            clevs = _build_adaptive_linear_levels(max(0.0, use_lo), use_hi, target_bins=11, max_levels=13, min_levels=6, candidates=[5, 10, 15, 20, 25, 30], clamp_zero=True)
        else:
            clevs = [220, 240, 260, 280, 300, 320, 340, 360, 380, 420]
        colors = _interp_rgb_ramp(COLOR_RAMPS["hgt"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, ""

    if v == "HINDEX":
        clevs = [2, 3, 4, 5, 6]
        colors = _interp_rgb_ramp(COLOR_RAMPS["rad"][2:], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, "Fire Weather Index"

    if v in ("CLWMR", "ICMR", "RWMR", "SNMR", "GRLE"):
        if has_data and vmax < 1e-4:
            clevs = [0.01, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5]
            note = "Trace / None"
        else:
            hi_m = max(0.05, vmax if (p99 <= 1e-4) else p995)
            clevs = _build_adaptive_linear_levels(0.0, hi_m, target_bins=10, max_levels=12, min_levels=5, clamp_zero=True)
            note = ""
        colors = _interp_rgb_ramp(COLOR_RAMPS["snow"], len(clevs) + 1)
        return _build_grads_palette_block(clevs, colors), clevs, note

    if v in ("SHTFL", "LHTFL", "GFLUX", "PEVPR"):
        if has_data and p01 < -5.0 and p99 > 5.0:
            lim = max(25.0, abs_p985)
            clevs = _build_symmetric_levels(lim, target_half=5, candidates=[10, 20, 25, 40, 50, 75, 100, 150])
            colors = _interp_rgb_ramp(COLOR_RAMPS["diverging_bwr"], len(clevs) + 1)
            return _build_grads_palette_block(clevs, colors), clevs, "<0 Downward | >0 Upward"
        elif has_data and (p99 - p01) > 2.0:
            clevs = _build_adaptive_linear_levels(
                p01,
                p99,
                target_bins=10,
                max_levels=13,
                min_levels=6,
                candidates=[5, 10, 20, 25, 40, 50, 75, 100],
                clamp_zero=(p01 >= 0.0),
            )
            colors = _interp_rgb_ramp(COLOR_RAMPS["rad"], len(clevs) + 1)
            return _build_grads_palette_block(clevs, colors), clevs, ""
        else:
            clevs = [-100, -60, -30, -10, 10, 30, 60, 100, 160, 240]
            colors = _interp_rgb_ramp(COLOR_RAMPS["diverging_bwr"], len(clevs) + 1)
            return _build_grads_palette_block(clevs, colors), clevs, ""

    # --- 14. UNIVERSAL DATA-DRIVEN FALLBACK (SPARSE-SAFE & CONSTANT-SAFE) ---
    if has_data:
        if eff_span > 1e-9:
            is_sparse = (p99 - p01) <= 1e-9
            note = "Sparse Field" if is_sparse else ""
            if use_lo < 0 < use_hi and min(abs(use_lo), abs(use_hi)) > 0.15 * max(abs(use_lo), abs(use_hi)):
                lim = abs_p985 if (not is_sparse and abs_p985 > 0) else max(abs(use_lo), abs(use_hi))
                clevs = _build_symmetric_levels(lim, target_half=5)
                colors = _interp_rgb_ramp(COLOR_RAMPS["diverging_bwr"], len(clevs) + 1)
                return _build_grads_palette_block(clevs, colors), clevs, note
            clevs = _build_adaptive_linear_levels(
                use_lo,
                use_hi,
                target_bins=10,
                max_levels=13,
                min_levels=6,
                clamp_zero=(vmin >= 0.0),
            )
            ramp_key = req if req in COLOR_RAMPS else "hgt"
            colors = _interp_rgb_ramp(COLOR_RAMPS[ramp_key], len(clevs) + 1)
            return _build_grads_palette_block(clevs, colors), clevs, note
        else:
            # Truly constant everywhere (vmin == vmax): avoid GrADS rainbow crash & avoid negative levels for >=0 fields
            center = p50
            if center == 0.0:
                clevs = [0.1, 0.25, 0.5, 0.75, 1.0]
            elif center > 0.0:
                delta = max(0.05 * center, 1e-4)
                clevs = [round(max(0.0, center + k * delta), 6) for k in (-2, -1, 0, 1, 2)]
                if clevs[0] == 0.0:
                    clevs = [round(center * f, 6) for f in (0.25, 0.5, 0.75, 1.0, 1.25)]
            else:
                delta = max(0.05 * abs(center), 1e-4)
                clevs = [round(center + k * delta, 6) for k in (-2, -1, 0, 1, 2)]
            ramp_key = req if req in COLOR_RAMPS else "hgt"
            colors = _interp_rgb_ramp(COLOR_RAMPS[ramp_key], len(clevs) + 1)
            return _build_grads_palette_block(clevs, colors), clevs, "Uniform Field"

    return "", [], ""


def _compute_smart_cint(var: str, level_short: str, valid_vals: np.ndarray, is_diff: bool = False) -> str:
    v = var.upper()
    pmb = _pressure_mb_from_level(level_short)

    if valid_vals.size >= 4:
        p02, p98 = [float(x) for x in np.percentile(valid_vals, [2, 98])]
        span = p98 - p02
        if span > 1e-6:
            if v in ("PRMSL", "MSLET"):
                return _fmt_num(_choose_nice_step(span, target_bins=12, candidates=[2, 4, 6, 8, 10]))
            if v == "PRES":
                return _fmt_num(_choose_nice_step(span, target_bins=12, candidates=[2, 4, 6, 8, 10, 20, 25, 40, 50, 75, 100]))
            if v == "HGT":
                return _fmt_num(_choose_nice_step(span, target_bins=12, candidates=[20, 30, 40, 60, 80, 120, 160, 200, 300, 500]))
            if v in ("TMP", "DPT", "TMAX", "TMIN", "APTMP", "POT", "ICETMP"):
                return _fmt_num(_choose_nice_step(span, target_bins=11, candidates=[1, 2, 3, 4, 5, 6, 8, 10]))
            if v in ("DLWRF", "ULWRF", "DSWRF", "USWRF"):
                return _fmt_num(_choose_nice_step(span, target_bins=7, candidates=[20, 25, 30, 40, 50, 75, 100]))
            return _fmt_num(_choose_nice_step(span, target_bins=10))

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
    if v in ("TMP", "DPT", "TMAX", "TMIN", "APTMP", "POT"):
        return "2" if is_diff else "4"
    if v == "RH":
        return "10"
    return ""


def _sanitize_ascii_title(text: str) -> str:
    """Converts common Unicode/mojibake punctuation to clean ASCII for GrADS & WordPress."""
    if not text:
        return ""
    replacements = [
        ("â€”", "-"),
        ("â€“", "-"),
        ("—", "-"),
        ("–", "-"),
        ("°", " deg"),
        ("'", ""),
    ]
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    out = re.sub(r"[^\x20-\x7E]", "", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _is_stale_or_auto_title(title: str, p_var: str = "", p_short: str = "") -> bool:
    if not title or not title.strip():
        return True
    t = _sanitize_ascii_title(title)
    tl = t.lower()

    if re.fullmatch(r"wxmaps\.net\s+\d{8}\s+\d{2}z\s*\+\d{1,3}h", tl):
        return True
    if re.search(r"\bgfs\b.*\b\d{8}\s+\d{2}z\s*\+\d{1,3}h\b", tl):
        return True
    if tl.startswith("gfs 0.25 |") or tl.startswith("wxmaps.net"):
        return True

    pv = (p_var or "").upper()
    ps = (p_short or "").lower()
    if pv:
        if "surface temperature" in tl or "2m temperature" in tl:
            if pv != "TMP" or ps not in ("2m", "sfc"):
                return True
        if "vertical velocity" in tl and pv != "VVEL":
            return True
        if ("precip" in tl or "rain" in tl) and pv not in ("APCP", "ACPCP", "NCPCP", "PRATE", "PWAT"):
            return True
        if "geopotential" in tl and pv != "HGT":
            return True
        if "snow" in tl and pv not in ("SNOD", "WEASD"):
            return True
        if "cape" in tl and pv != "CAPE":
            return True
        if ("mslp" in tl or "sea level pressure" in tl) and pv not in ("PRMSL", "MSLET"):
            return True

    return False


def _axis_tick_commands(domain: dict) -> list[str]:
    lon_span = abs(domain["lon_max"] - domain["lon_min"])
    lat_span = abs(domain["lat_max"] - domain["lat_min"])

    def _pick_tick(span, target=7):
        for step in (0.5, 1, 2, 3, 5, 10, 15, 20, 30, 45, 60):
            if span / step <= target + 2:
                return step
        return 60

    xint = _pick_tick(lon_span, target=8)
    yint = _pick_tick(lat_span, target=6)
    return [
        f"'set xlint {_fmt_num(xint)}'",
        f"'set ylint {_fmt_num(yint)}'",
        "'set xlopts 90 4 0.105'",
        "'set ylopts 90 4 0.105'",
    ]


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

    # Never truncate Init/Valid timestamps; only shorten unit_str if the full line is too wide
    prefix = "NOAA GFS 0.25 | "
    suffix = f" | {time_str}"
    max_total = 122
    max_unit = max(12, max_total - len(prefix) - len(suffix))
    if len(unit_str) > max_unit:
        unit_str = unit_str[: max_unit - 3].rstrip(", ") + "..."
    text = f"{prefix}{unit_str}{suffix}".replace("'", "")

    if len(text) <= 86:
        sx, sy = "0.086", "0.096"
    elif len(text) <= 106:
        sx, sy = "0.072", "0.082"
    else:
        sx, sy = "0.064", "0.074"

    return [
        "'set rgb 96 244 247 250'",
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
        if var.upper() in NO_F000_VARS and fhr == 0:
            return {"ok": False, "bytes": 0}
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


def generate_default_body(
    payload: dict,
    date_ymd: str,
    run_hh: str,
    fhour: int,
    grids: dict | None = None,
    lats: np.ndarray | None = None,
    lons: np.ndarray | None = None,
    domain: dict | None = None,
    fields_meta: dict | None = None,
) -> tuple[str, dict]:
    grids = grids or {}
    fields_meta = fields_meta or {}
    domain = domain or {"lat_min": -90, "lat_max": 90, "lon_min": -180, "lon_max": 180}

    primary = payload.get("primary", {})
    p_var = primary.get("var", "VVEL").upper()
    p_lvl = source_level_from_any(primary.get("level", "700_mb"))
    p_short = short_level_from_source(p_lvl)
    pmb = _pressure_mb_from_level(p_short)

    if p_var in ("WIND", "WSPD"):
        u_gname = grads_var_name("UGRD", p_lvl)
        v_gname = grads_var_name("VGRD", p_lvl)
        p_gname = f"WIND_{p_short}"
        p_expr = f"mag({u_gname},{v_gname})"
        p_unit = "m/s"
        if u_gname in grids and v_gname in grids:
            u_a, v_a = grids[u_gname], grids[v_gname]
            raw_speed = np.where(
                (np.abs(u_a + 9999.0) > 1.0) & (np.abs(v_a + 9999.0) > 1.0),
                np.hypot(u_a, v_a),
                -9999.0,
            ).astype(np.float32)
            p_valid = _extract_domain_valid_array(raw_speed, lats, lons, domain, lambda x: x)
        else:
            p_valid = np.array([], dtype=np.float64)
    else:
        p_gname = grads_var_name(p_var, p_lvl)
        p_expr, p_unit, p_conv = get_standard_transform(p_var, p_gname, fields_meta.get(p_gname))
        p_valid = (
            _extract_domain_valid_array(grids[p_gname], lats, lons, domain, p_conv)
            if p_gname in grids
            else np.array([], dtype=np.float64)
        )

    pal_cmds, clevs, style_note = compute_smart_palette(
        p_var, p_short, primary.get("palette", "auto"), p_valid
    )

    stats = {}
    if p_valid.size > 0:
        stats = {
            "min": round(float(np.min(p_valid)), 2),
            "max": round(float(np.max(p_valid)), 2),
            "mean": round(float(np.mean(p_valid)), 2),
            "unit": p_unit,
        }

    lines = [
        "'set parea 0.78 10.42 1.38 7.52'",
        *_axis_tick_commands(domain),
        "'set gxout shaded'",
        pal_cmds,
        f"'d {p_expr}'",
        f"'run cbarn.gs {p_unit}'",
    ]

    overlay = payload.get("overlay", {})
    mode = (overlay.get("mode") or "none").lower()
    overlay_label = ""

    if mode == "none":
        if p_var == "HGT" and len(clevs) >= 2:
            step = clevs[1] - clevs[0]
            lines.extend([
                "'set gxout contour'",
                f"'set cint {_fmt_num(step)}'",
                "'set ccolor 90'",
                "'set cthick 4'",
                "'set clopts 90 4 0.095'",
                "'set clab masked'",
                f"'d {p_expr}'",
            ])
        elif p_var in ("PRMSL", "MSLET", "PRES"):
            cint = _compute_smart_cint(p_var, p_short, p_valid, is_diff=False)
            lines.extend([
                "'set gxout contour'",
                f"'set cint {cint}'",
                "'set ccolor 90'",
                "'set cthick 4'",
                "'set clopts 90 4 0.095'",
                "'set clab masked'",
                f"'d {p_expr}'",
            ])
        elif p_var in ("TMP", "TMAX", "TMIN") and (pmb is None or pmb >= 700) and p_valid.size > 0:
            if float(np.min(p_valid)) < 0.0 < float(np.max(p_valid)):
                lines.extend([
                    "'set gxout contour'",
                    "'set clevs 0'",
                    "'set ccolor 90'",
                    "'set cstyle 2'",
                    "'set cthick 6'",
                    "'set clopts 90 5 0.10'",
                    "'set clab masked'",
                    f"'d {p_expr}'",
                ])

    elif mode == "contour" and overlay.get("var"):
        o_var = overlay["var"].upper()
        o_lvl = source_level_from_any(overlay.get("level", "500_mb"))
        o_short = short_level_from_source(o_lvl)
        o_gname = grads_var_name(o_var, o_lvl)
        o_expr, o_unit, o_conv = get_standard_transform(o_var, o_gname, fields_meta.get(o_gname))
        o_valid = (
            _extract_domain_valid_array(grids[o_gname], lats, lons, domain, o_conv)
            if o_gname in grids
            else np.array([], dtype=np.float64)
        )
        o_human = f"{human_level_label(o_short)} {VAR_DISPLAY_NAMES.get(o_var, o_var)}"
        overlay_label = f" + {o_human} ({o_unit})"
        user_cint = str(overlay.get("cint") or "").strip()
        cint = user_cint or _compute_smart_cint(o_var, o_short, o_valid, is_diff=False)

        lines.append("'set gxout contour'")
        if cint:
            lines.append(f"'set cint {cint}'")
        lines.append("'set rgb 85 20 24 32'")
        lines.append("'set ccolor 85'")
        lines.append("'set cthick 5'")
        lines.append("'set clopts 85 5 0.095'")
        lines.append("'set clab masked'")
        lines.append(f"'d {o_expr}'")

    elif mode == "diff" and overlay.get("var_a") and overlay.get("var_b"):
        a_var = overlay["var_a"].upper()
        b_var = overlay["var_b"].upper()
        a_lvl = source_level_from_any(overlay["level_a"])
        b_lvl = source_level_from_any(overlay["level_b"])
        a_short = short_level_from_source(a_lvl)
        b_short = short_level_from_source(b_lvl)
        a_name = grads_var_name(a_var, a_lvl)
        b_name = grads_var_name(b_var, b_lvl)

        if a_var in ("TMP", "DPT", "TMAX", "TMIN", "APTMP"):
            d_unit = "deg C"
            diff_expr = f"{a_name} - {b_name}"
            diff_scale = 1.0
        elif a_var in ("PRMSL", "MSLET", "PRES"):
            d_unit = "hPa"
            diff_expr = f"({a_name} - {b_name}) / 100.0"
            diff_scale = 0.01
        else:
            _, d_unit, _ = get_standard_transform(a_var, a_name, fields_meta.get(a_name))
            diff_expr = f"{a_name} - {b_name}"
            diff_scale = 1.0

        if a_name in grids and b_name in grids:
            a_arr, b_arr = grids[a_name], grids[b_name]
            d_arr = np.where(
                (np.abs(a_arr + 9999.0) > 1.0) & (np.abs(b_arr + 9999.0) > 1.0),
                (a_arr - b_arr) * diff_scale,
                -9999.0,
            ).astype(np.float32)
            d_valid = _extract_domain_valid_array(d_arr, lats, lons, domain, lambda x: x)
        else:
            d_valid = np.array([], dtype=np.float64)

        overlay_label = f" + {a_var}({a_short}-{b_short}) ({d_unit})"
        user_cint = str(overlay.get("cint") or "").strip()
        cint = user_cint or _compute_smart_cint(a_var, a_short, d_valid, is_diff=True)

        lines.extend([
            "'set gxout contour'",
            f"'set cint {cint}'" if cint else "",
            "'set rgb 85 145 24 28'",
            "'set ccolor 85'",
            "'set cthick 5'",
            "'set clopts 85 5 0.095'",
            "'set clab masked'",
            f"'d {diff_expr}'",
        ])

    elif mode == "barbs":
        b_lvl = source_level_from_any(overlay.get("level") or p_lvl)
        u_b = grads_var_name("UGRD", b_lvl)
        v_b = grads_var_name("VGRD", b_lvl)
        b_short = short_level_from_source(b_lvl)
        lon_span = max(5.0, abs(domain["lon_max"] - domain["lon_min"]))
        skip_n = max(2, min(10, int(round(lon_span / 12.0))))
        overlay_label = f" + Wind Barbs ({human_level_label(b_short)}, kt)"
        lines.extend([
            "'set gxout barb'",
            "'set ccolor 90'",
            "'set cthick 3'",
            "'set digsiz 0.045'",
            f"'d skip({u_b}*1.94384,{skip_n},{skip_n});skip({v_b}*1.94384,{skip_n},{skip_n})'",
        ])

    init_dt = datetime.strptime(f"{date_ymd}{run_hh}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
    valid_dt = init_dt + timedelta(hours=fhour)
    var_pretty = VAR_DISPLAY_NAMES.get(p_var, p_var)
    lvl_pretty = human_level_label(p_short)
    raw_user_title = (payload.get("title") or "").strip()

    if _is_stale_or_auto_title(raw_user_title, p_var, p_short):
        main_title = f"{lvl_pretty} {var_pretty} [{p_unit}]{overlay_label}"
    else:
        main_title = _sanitize_ascii_title(raw_user_title)

    sub_parts = [
        "GFS 0.25",
        f"Init: {init_dt.strftime('%Y-%m-%d %HZ')}",
        f"Valid: {valid_dt.strftime('%a %Y-%m-%d %HZ')} (+{fhour:03d}h)",
    ]
    if stats:
        sub_parts.append(f"Min: {_fmt_num(stats['min'])} / Max: {_fmt_num(stats['max'])} {p_unit}")
    if style_note:
        sub_parts.append(style_note)

    safe_main = _sanitize_ascii_title(main_title)[:98]
    safe_sub = _sanitize_ascii_title(" | ".join(sub_parts))[:125]
    main_sz = "0.175 0.195" if len(safe_main) <= 58 else "0.145 0.165"
    sub_sz = "0.105 0.118" if len(safe_sub) <= 95 else "0.090 0.102"

    lines.extend([
        "'set string 90 c 6 0'",
        f"'set strsiz {main_sz}'",
        f"'draw string 5.60 8.12 {safe_main}'",
        "'set string 91 c 4 0'",
        f"'set strsiz {sub_sz}'",
        f"'draw string 5.60 7.78 {safe_sub}'",
    ])

    return "\n".join([ln for ln in lines if ln]), stats


def main():
    job_id = re.sub(r"[^A-Za-z0-9_-]", "", os.environ.get("JOB_ID", "wxm_test"))[:32] or "wxm_test"
    payload = json.loads(os.environ.get("PAYLOAD_JSON", "{}"))

    work_dir = Path(f"/tmp/wxm_work_{job_id}")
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

    raw_title = (payload.get("title") or "").strip()
    meta_title = (
        f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h"
        if _is_stale_or_auto_title(raw_title)
        else _sanitize_ascii_title(raw_title)
    )

    meta = {
        "id": job_id,
        "status": "error",
        "title": meta_title,
        "date": date_ymd,
        "run": run_hh,
        "hour": fhour,
        "valid_time": valid_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "domain": domain,
        "public": bool(payload.get("public", True)),
        "custom_script": bool(payload.get("custom_script")),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "point": None,
        "stats": None,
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
                ov_mode = (overlay.get("mode") or "none").lower()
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
                body_gs, stats = generate_default_body(
                    payload,
                    date_ymd,
                    run_hh,
                    fhour,
                    grids=grids,
                    lats=lats,
                    lons=lons,
                    domain=domain,
                    fields_meta=fields_meta,
                )
                if stats:
                    meta["stats"] = stats
                p_var_u = (payload.get("primary", {}).get("var") or "VVEL").upper()
                p_lvl_s = short_level_from_source(source_level_from_any(payload.get("primary", {}).get("level", "700_mb")))
                if _is_stale_or_auto_title(raw_title, p_var_u, p_lvl_s):
                    meta["title"] = f"{human_level_label(p_lvl_s)} {VAR_DISPLAY_NAMES.get(p_var_u, p_var_u)} - GFS {date_ymd} {run_hh}Z +{fhour:03d}h"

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
            "'set rgb 90  22  28  38'",
            "'set rgb 91  72  84  98'",
            "'set rgb 92 178 188 200'",
            "'set mpdset hires'",
            "'set poli on'",
            "'set mpdraw on'",
            "'set map 90 1 5'",
            "'set mpt 0 90 1 5'",
            "'set mpt 1 91 1 3'",
            "'set mpt 2 off'",
            "'set grads off'",
            "'set grid on 5 92'",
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
            "'gxprint plot.png x1600 y1120 white'",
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
            plon_adj = plon % 360.0 if (float(np.min(lons)) >= 0.0 and plon < 0.0) else plon
            ilat = int(np.argmin(np.abs(lats - plat)))
            ilon = int(np.argmin(np.abs(lons - plon_adj)))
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
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)

    (out_dir / f"{job_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {job_id} with status={meta['status']}")


if __name__ == "__main__":
    main()
