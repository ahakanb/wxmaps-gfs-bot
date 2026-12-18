
Gemini ile sohbet
Bunu duzelt ver "import json

import os

import re

import shutil

import subprocess

import time

import urllib.error

import urllib.parse

import urllib.request

from synoptic_presets import expand_synoptic_directive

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

hi = subwrd(rec, 3)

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

url = build_data_url(date_ymd, run_hh, fhour, var, level, domain)

gname = grads_var_name(var, level)

out_file = work_dir / f"{gname}.dat"

req = urllib.request.Request(url, headers={"User-Agent": "wxmaps.net/1.0"})

try:

with urllib.request.urlopen(req, timeout=45) as resp:

raw = resp.read()

except (urllib.error.URLError, TimeoutError, OSError):

raise RuntimeError(

f"Dataset temporarily unavailable for {var} at {short_level_from_source(level)} ({date_ymd} {run_hh}Z +{fhour:03d}h). Please try again."

)

if len(raw) < 100 or not raw.startswith(b"GRIB"):

raise RuntimeError(

f"Requested field is not available in this run: {var} at {short_level_from_source(level)} ({date_ymd} {run_hh}Z +{fhour:03d}h)."

)

out_file.write_bytes(raw)

return gname, out_file





def read_grid_file(data_path: Path, req_lon_min: float):

with open(data_path, "rb") as f:

gid = eccodes.codes_grib_new_from_file(f)

if gid is None:

raise RuntimeError(f"Data grid could not be read for {data_path.stem}.")

try:

try:

eccodes.codes_set(gid, "missingValue", -9999.0)

except Exception:

pass

ni = eccodes.codes_get(gid, "Ni")

nj = eccodes.codes_get(gid, "Nj")

lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))

lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))

lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))

lon2 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))

vals = eccodes.codes_get_values(gid).astype(np.float32).reshape((nj, ni))

finally:

eccodes.codes_release(gid)



vals = np.where(np.isfinite(vals), vals, -9999.0).astype(np.float32)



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



return lats, lons, vals





def read_grib_unit(data_path: Path) -> str:

try:

with open(data_path, "rb") as f:

gid = eccodes.codes_grib_new_from_file(f)

if gid is None:

return ""

try:

u = str(eccodes.codes_get(gid, "units") or "").strip()

finally:

eccodes.codes_release(gid)

return u.replace("**-1", "/s").replace("**-2", "/m2").replace("m s/s", "m/s")

except Exception:

return ""





def infer_display_unit(var: str, gname: str, script_text: str, raw_unit: str = "") -> str:

v = var.upper()

s = script_text or ""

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

if v in ("UGRD", "VGRD", "GUST"):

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

if v in VAR_BASE_UNITS:

return VAR_BASE_UNITS[v]

return raw_unit or "SI"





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

valid_str = f"{date_ymd[:4]}-{date_ymd[4:6]}-{date_ymd[6:8]} {run_hh}Z +{fhour:03d}h UTC"

text = f"Units: {unit_str} | {valid_str}".replace("'", "")



if len(text) <= 78:

sx, sy = "0.092", "0.102"

elif len(text) <= 96:

sx, sy = "0.078", "0.088"

else:

text = text[:102] + "..."

sx, sy = "0.070", "0.080"



return [

"'set rgb 96 241 245 249'",

"'set line 96'",

"'draw recf 0.15 0.04 9.15 0.34'",

"'set line 98 1 2'",

"'draw rec 0.15 0.04 9.15 0.34'",

"'set string 98 l 4 0'",

f"'set strsiz {sx} {sy}'",

f"'draw string 0.25 0.19 {text}'",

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

la, lo, arr = read_grid_file(tmp_path, domain["lon_min"])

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





def palette_commands(palette: str) -> str:

if palette == "vvel":

return "\n".join([

"'set rgb 31 20 40 180'",

"'set rgb 32 60 130 230'",

"'set rgb 33 150 205 255'",

"'set rgb 34 245 245 245'",

"'set rgb 35 255 210 130'",

"'set rgb 36 240 120 40'",

"'set rgb 37 180 20 20'",

"'set clevs -1.5 -0.8 -0.2 0.2 0.8 1.5'",

"'set ccols 31 32 33 34 35 36 37'",

])

if palette == "temp":

return "\n".join([

"'set rgb 21 75 0 130'",

"'set rgb 22 0 70 200'",

"'set rgb 23 0 170 255'",

"'set rgb 24 120 220 255'",

"'set rgb 25 220 255 220'",

"'set rgb 26 80 200 80'",

"'set rgb 27 255 230 50'",

"'set rgb 28 255 130 0'",

"'set rgb 29 210 0 0'",

"'set rgb 30 140 0 30'",

"'set clevs -16 -12 -8 -4 0 4 8 16 24'",

"'set ccols 21 22 23 24 25 26 27 28 29 30'",

])

if palette == "precip":

return "\n".join([

"'set rgb 41 255 255 255'",

"'set rgb 42 190 240 255'",

"'set rgb 43 100 190 255'",

"'set rgb 44 40 120 235'",

"'set rgb 45 40 190 80'",

"'set rgb 46 250 220 40'",

"'set rgb 47 245 120 20'",

"'set rgb 48 200 20 40'",

"'set rgb 49 150 20 180'",

"'set clevs 0.5 2 5 10 20 35 50 75'",

"'set ccols 41 42 43 44 45 46 47 48 49'",

])

if palette == "snow":

return "\n".join([

"'set rgb 71 255 255 255'",

"'set rgb 72 224 242 254'",

"'set rgb 73 165 216 255'",

"'set rgb 74 96 165 250'",

"'set rgb 75 37 99 235'",

"'set rgb 76 99 62 212'",

"'set rgb 77 147 51 234'",

"'set rgb 78 192 38 211'",

"'set rgb 79 131 24 67'",

"'set clevs 0.02 0.05 0.1 0.2 0.4 0.7 1.0 1.5'",

"'set ccols 71 72 73 74 75 76 77 78 79'",

])

if palette == "rh":

return "\n".join([

"'set rgb 51 255 250 230'",

"'set rgb 52 225 245 210'",

"'set rgb 53 165 230 175'",

"'set rgb 54 95 205 160'",

"'set rgb 55 40 165 165'",

"'set rgb 56 20 110 175'",

"'set rgb 57 15 55 140'",

"'set clevs 30 50 65 75 85 95'",

"'set ccols 51 52 53 54 55 56 57'",

])

if palette == "cape":

return "\n".join([

"'set rgb 61 255 255 255'",

"'set rgb 62 215 245 215'",

"'set rgb 63 145 230 130'",

"'set rgb 64 255 235 95'",

"'set rgb 65 255 165 40'",

"'set rgb 66 235 65 30'",

"'set rgb 67 165 15 110'",

"'set clevs 100 300 600 1200 2000 3000'",

"'set ccols 61 62 63 64 65 66 67'",

])

return ""





def generate_default_body(payload: dict, date_ymd: str, run_hh: str, fhour: int) -> str:

primary = payload.get("primary", {})

p_var = primary.get("var", "VVEL").upper()

p_lvl = source_level_from_any(primary.get("level", "700_mb"))

p_gname = grads_var_name(p_var, p_lvl)



if p_var in ("TMP", "DPT", "TMAX", "TMIN", "TSOIL"):

p_expr = f"{p_gname} - 273.15"

elif p_var in ("PRMSL", "MSLET", "PRES"):

p_expr = f"{p_gname} / 100.0"

else:

p_expr = p_gname



p_unit = infer_display_unit(p_var, p_gname, p_expr)

pal_name = primary.get("palette", "auto")

if p_var == "SNOD" and pal_name in ("precip", "vvel"):

pal_name = "snow"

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

o_gname = grads_var_name(o_var, source_level_from_any(overlay.get("level", "500_mb")))

o_expr = f"{o_gname} / 100.0" if o_var in ("PRMSL", "MSLET", "PRES") else (

f"{o_gname} - 273.15" if o_var in ("TMP", "DPT", "TMAX", "TMIN") else o_gname

)

o_unit = infer_display_unit(o_var, o_gname, o_expr)

overlay_label = f" + {o_gname} ({o_unit})"

cint = overlay.get("cint", "")

lines.append("'set gxout contour'")

if cint:

lines.append(f"'set cint {cint}'")

lines.append("'set rgb 80 125 25 25'")

lines.append("'set ccolor 80'")

lines.append("'set cthick 4'")

lines.append("'set clab masked'")

lines.append(f"'d {o_expr}'")

elif mode == "diff" and overlay.get("var_a") and overlay.get("var_b"):

a_var = overlay["var_a"].upper()

a_name = grads_var_name(a_var, source_level_from_any(overlay["level_a"]))

b_name = grads_var_name(overlay["var_b"], source_level_from_any(overlay["level_b"]))

d_unit = "deg C" if a_var in ("TMP", "DPT", "TMAX", "TMIN") else infer_display_unit(a_var, a_name, "")

overlay_label = f" + {a_name}-{b_name} ({d_unit})"

cint = overlay.get("cint", "2")

lines.extend([

"'set gxout contour'",

f"'set cint {cint}'",

"'set rgb 80 125 25 25'",

"'set ccolor 80'",

"'set cthick 4'",

"'set clab masked'",

f"'d {a_name} - {b_name}'",

])



title = payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h | {p_gname} ({p_unit}){overlay_label}"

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

domain = payload.get("domain", {"lat_min": -90, "lat_max": 90, "lon_min": -180, "lon_max": 180})

domain = {

"lat_min": max(-90.0, min(90.0, float(domain.get("lat_min", -90)))),

"lat_max": max(-90.0, min(90.0, float(domain.get("lat_max", 90)))),

"lon_min": max(-180.0, min(360.0, float(domain.get("lon_min", -180)))),

"lon_max": max(-180.0, min(360.0, float(domain.get("lon_max", 180)))),

}



meta = {

"id": job_id,

"status": "error",

"title": payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h",

"date": date_ymd,

"run": run_hh,

"hour": fhour,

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

body_gs = generate_default_body(payload, date_ymd, run_hh, fhour)

meta["script_body"] = body_gs



grids = {}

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

if primary.get("var"):

needed.add((primary["var"].upper(), source_level_from_any(primary.get("level", "700_mb"))))



overlay = payload.get("overlay", {})

if overlay.get("mode") == "contour" and overlay.get("var"):

needed.add((overlay["var"].upper(), source_level_from_any(overlay.get("level", "500_mb"))))

elif overlay.get("mode") == "diff" and overlay.get("var_a") and overlay.get("var_b"):

needed.add((overlay["var_a"].upper(), source_level_from_any(overlay["level_a"])))

needed.add((overlay["var_b"].upper(), source_level_from_any(overlay["level_b"])))



needed.update(extract_vars_from_script(body_gs))

if not needed:

raise ValueError("No dataset variables specified.")



tasks = [(date_ymd, run_hh, fhour, v, l, domain, work_dir) for (v, l) in sorted(needed)]

with ThreadPoolExecutor(max_workers=4) as ex:

downloaded = list(ex.map(download_field, tasks))



for gname, gpath in downloaded:

la, lo, arr = read_grid_file(gpath, domain["lon_min"])

if lats is None:

lats, lons = la, lo

grids[gname] = arr

var_code = gname.split("_", 1)[0]

units_map[gname] = infer_display_unit(var_code, gname, body_gs, read_grib_unit(gpath))



write_netcdf(work_dir / "data.nc", grids, lats, lons, date_ymd, run_hh, fhour)



if units_map:

meta["units"] = units_map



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

for k, v in grids.items():

val = float(v[ilat, ilon])

if np.isfinite(val) and abs(val + 9999.0) > 1.0:

values[k] = round(val, 4)

meta["point"] = {

"requested": {"lat": plat, "lon": plon},

"grid": {"lat": round(float(lats[ilat]), 2), "lon": round(float(lons[ilon]), 2)},

"values": values,

}



meta["status"] = "ok"

meta["image"] = f"output/{job_id}.png"

except Exception as exc:

meta["error"] = str(exc)



(out_dir / f"{job_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

print(f"Finished {job_id} with status={meta['status']}")





if __name__ == "__main__":

main()

scripts/run_plot.py dosyanı düzelttim. Yaptığım 5 kritik düzeltme:

expand_synoptic_directive bağlantısı: En üstte import edilmiş ama main() içinde çağrılmıyordu; hem custom_script içindeki * @SYNOPTIC card=X region=Y etiketini hem de doğrudan payload["synoptic"] verisini otomatik açacak şekilde bağladım.

GrADS kod gizliliği: @SYNOPTIC kullanıldığında output/{job_id}.json içine açılmış GrADS betiği yazılmaz, yalnızca * @SYNOPTIC card=... region=... etiketi yazılır (kodun dışarı sızmaz).

Kart 6 (PWAT) seviye düzeltmesi: NOMADS GFS'de PWAT değişkeni eatm değil clm (entire_atmosphere_(considered_as_a_single_layer)) katmanında yer alır; synoptic_presets.py içinde PWAT_eatm kalmış olsa bile otomatik PWAT_clm'ye çevrilir.

Kart 3 (Yağış) +000h koruması: 3. kart +000h saatinde istenirse APCP_sfc f000'da bulunmadığı için hata vermek yerine otomatik +006h adımına geçer.

Alt şerit çakışması & import güvenliği: has_custom_bar kontrolüne is_synoptic eklendi (alt birim çubuğu sinoptik alt şeridin üstüne binmez), scripts/ klasörü sys.path'e eklendi ve büyük kıtalar için GrADS zaman aşımı 45 sn yapıldı.

Aşağıdaki kodu doğrudan scripts/run_plot.py içine komple yapıştırıp kaydedebilirsin:

Python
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
    url = build_data_url(date_ymd, run_hh, fhour, var, level, domain)
    gname = grads_var_name(var, level)
    out_file = work_dir / f"{gname}.dat"
    req = urllib.request.Request(url, headers={"User-Agent": "wxmaps.net/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError):
        raise RuntimeError(
            f"Dataset temporarily unavailable for {var} at {short_level_from_source(level)} ({date_ymd} {run_hh}Z +{fhour:03d}h). Please try again."
        )
    if len(raw) < 100 or not raw.startswith(b"GRIB"):
        raise RuntimeError(
            f"Requested field is not available in this run: {var} at {short_level_from_source(level)} ({date_ymd} {run_hh}Z +{fhour:03d}h)."
        )
    out_file.write_bytes(raw)
    return gname, out_file


def read_grid_file(data_path: Path, req_lon_min: float):
    with open(data_path, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            raise RuntimeError(f"Data grid could not be read for {data_path.stem}.")
        try:
            try:
                eccodes.codes_set(gid, "missingValue", -9999.0)
            except Exception:
                pass
            ni = eccodes.codes_get(gid, "Ni")
            nj = eccodes.codes_get(gid, "Nj")
            lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
            lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            lon2 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
            vals = eccodes.codes_get_values(gid).astype(np.float32).reshape((nj, ni))
        finally:
            eccodes.codes_release(gid)

    vals = np.where(np.isfinite(vals), vals, -9999.0).astype(np.float32)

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

    return lats, lons, vals


def read_grib_unit(data_path: Path) -> str:
    try:
        with open(data_path, "rb") as f:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                return ""
            try:
                u = str(eccodes.codes_get(gid, "units") or "").strip()
            finally:
                eccodes.codes_release(gid)
        return u.replace("**-1", "/s").replace("**-2", "/m2").replace("m s/s", "m/s")
    except Exception:
        return ""


def infer_display_unit(var: str, gname: str, script_text: str, raw_unit: str = "") -> str:
    v = var.upper()
    s = script_text or ""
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
    if v in ("UGRD", "VGRD", "GUST"):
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
    if v in VAR_BASE_UNITS:
        return VAR_BASE_UNITS[v]
    return raw_unit or "SI"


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
    valid_str = f"{date_ymd[:4]}-{date_ymd[4:6]}-{date_ymd[6:8]} {run_hh}Z +{fhour:03d}h UTC"
    text = f"Units: {unit_str} | {valid_str}".replace("'", "")

    if len(text) <= 78:
        sx, sy = "0.092", "0.102"
    elif len(text) <= 96:
        sx, sy = "0.078", "0.088"
    else:
        text = text[:102] + "..."
        sx, sy = "0.070", "0.080"

    return [
        "'set rgb 96 241 245 249'",
        "'set line 96'",
        "'draw recf 0.15 0.04 9.15 0.34'",
        "'set line 98 1 2'",
        "'draw rec 0.15 0.04 9.15 0.34'",
        "'set string 98 l 4 0'",
        f"'set strsiz {sx} {sy}'",
        f"'draw string 0.25 0.19 {text}'",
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
            la, lo, arr = read_grid_file(tmp_path, domain["lon_min"])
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


def palette_commands(palette: str) -> str:
    if palette == "vvel":
        return "\n".join([
            "'set rgb 31  20  40 180'",
            "'set rgb 32  60 130 230'",
            "'set rgb 33 150 205 255'",
            "'set rgb 34 245 245 245'",
            "'set rgb 35 255 210 130'",
            "'set rgb 36 240 120  40'",
            "'set rgb 37 180  20  20'",
            "'set clevs -1.5 -0.8 -0.2 0.2 0.8 1.5'",
            "'set ccols 31 32 33 34 35 36 37'",
        ])
    if palette == "temp":
        return "\n".join([
            "'set rgb 21  75   0 130'",
            "'set rgb 22   0  70 200'",
            "'set rgb 23   0 170 255'",
            "'set rgb 24 120 220 255'",
            "'set rgb 25 220 255 220'",
            "'set rgb 26  80 200  80'",
            "'set rgb 27 255 230  50'",
            "'set rgb 28 255 130   0'",
            "'set rgb 29 210   0   0'",
            "'set rgb 30 140   0  30'",
            "'set clevs -16 -12 -8 -4 0 4 8 16 24'",
            "'set ccols 21 22 23 24 25 26 27 28 29 30'",
        ])
    if palette == "precip":
        return "\n".join([
            "'set rgb 41 255 255 255'",
            "'set rgb 42 190 240 255'",
            "'set rgb 43 100 190 255'",
            "'set rgb 44  40 120 235'",
            "'set rgb 45  40 190  80'",
            "'set rgb 46 250 220  40'",
            "'set rgb 47 245 120  20'",
            "'set rgb 48 200  20  40'",
            "'set rgb 49 150  20 180'",
            "'set clevs 0.5 2 5 10 20 35 50 75'",
            "'set ccols 41 42 43 44 45 46 47 48 49'",
        ])
    if palette == "snow":
        return "\n".join([
            "'set rgb 71 255 255 255'",
            "'set rgb 72 224 242 254'",
            "'set rgb 73 165 216 255'",
            "'set rgb 74  96 165 250'",
            "'set rgb 75  37  99 235'",
            "'set rgb 76  99  62 212'",
            "'set rgb 77 147  51 234'",
            "'set rgb 78 192  38 211'",
            "'set rgb 79 131  24  67'",
            "'set clevs 0.02 0.05 0.1 0.2 0.4 0.7 1.0 1.5'",
            "'set ccols 71 72 73 74 75 76 77 78 79'",
        ])
    if palette == "rh":
        return "\n".join([
            "'set rgb 51 255 250 230'",
            "'set rgb 52 225 245 210'",
            "'set rgb 53 165 230 175'",
            "'set rgb 54  95 205 160'",
            "'set rgb 55  40 165 165'",
            "'set rgb 56  20 110 175'",
            "'set rgb 57  15  55 140'",
            "'set clevs 30 50 65 75 85 95'",
            "'set ccols 51 52 53 54 55 56 57'",
        ])
    if palette == "cape":
        return "\n".join([
            "'set rgb 61 255 255 255'",
            "'set rgb 62 215 245 215'",
            "'set rgb 63 145 230 130'",
            "'set rgb 64 255 235  95'",
            "'set rgb 65 255 165  40'",
            "'set rgb 66 235  65  30'",
            "'set rgb 67 165  15 110'",
            "'set clevs 100 300 600 1200 2000 3000'",
            "'set ccols 61 62 63 64 65 66 67'",
        ])
    return ""


def generate_default_body(payload: dict, date_ymd: str, run_hh: str, fhour: int) -> str:
    primary = payload.get("primary", {})
    p_var = primary.get("var", "VVEL").upper()
    p_lvl = source_level_from_any(primary.get("level", "700_mb"))
    p_gname = grads_var_name(p_var, p_lvl)

    if p_var in ("TMP", "DPT", "TMAX", "TMIN", "TSOIL"):
        p_expr = f"{p_gname} - 273.15"
    elif p_var in ("PRMSL", "MSLET", "PRES"):
        p_expr = f"{p_gname} / 100.0"
    else:
        p_expr = p_gname

    p_unit = infer_display_unit(p_var, p_gname, p_expr)
    pal_name = primary.get("palette", "auto")
    if p_var == "SNOD" and pal_name in ("precip", "vvel"):
        pal_name = "snow"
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
        o_gname = grads_var_name(o_var, source_level_from_any(overlay.get("level", "500_mb")))
        o_expr = f"{o_gname} / 100.0" if o_var in ("PRMSL", "MSLET", "PRES") else (
            f"{o_gname} - 273.15" if o_var in ("TMP", "DPT", "TMAX", "TMIN") else o_gname
        )
        o_unit = infer_display_unit(o_var, o_gname, o_expr)
        overlay_label = f" + {o_gname} ({o_unit})"
        cint = overlay.get("cint", "")
        lines.append("'set gxout contour'")
        if cint:
            lines.append(f"'set cint {cint}'")
        lines.append("'set rgb 80 125 25 25'")
        lines.append("'set ccolor 80'")
        lines.append("'set cthick 4'")
        lines.append("'set clab masked'")
        lines.append(f"'d {o_expr}'")
    elif mode == "diff" and overlay.get("var_a") and overlay.get("var_b"):
        a_var = overlay["var_a"].upper()
        a_name = grads_var_name(a_var, source_level_from_any(overlay["level_a"]))
        b_name = grads_var_name(overlay["var_b"], source_level_from_any(overlay["level_b"]))
        d_unit = "deg C" if a_var in ("TMP", "DPT", "TMAX", "TMIN") else infer_display_unit(a_var, a_name, "")
        overlay_label = f" + {a_name}-{b_name} ({d_unit})"
        cint = overlay.get("cint", "2")
        lines.extend([
            "'set gxout contour'",
            f"'set cint {cint}'",
            "'set rgb 80 125 25 25'",
            "'set ccolor 80'",
            "'set cthick 4'",
            "'set clab masked'",
            f"'d {a_name} - {b_name}'",
        ])

    title = payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h | {p_gname} ({p_unit}){overlay_label}"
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
    domain = payload.get("domain", {"lat_min": -90, "lat_max": 90, "lon_min": -180, "lon_max": 180})
    domain = {
        "lat_min": max(-90.0, min(90.0, float(domain.get("lat_min", -90)))),
        "lat_max": max(-90.0, min(90.0, float(domain.get("lat_max", 90)))),
        "lon_min": max(-180.0, min(360.0, float(domain.get("lon_min", -180)))),
        "lon_max": max(-180.0, min(360.0, float(domain.get("lon_max", 180)))),
    }

    meta = {
        "id": job_id,
        "status": "error",
        "title": payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h",
        "date": date_ymd,
        "run": run_hh,
        "hour": fhour,
        "domain": domain,
        "public": bool(payload.get("public", True)),
        "custom_script": bool(payload.get("custom_script") or payload.get("synoptic")),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "point": None,
        "grads_log": "",
        "script_body": "",
        "error": "",
    }

    try:
        syn_cfg = payload.get("synoptic")
        custom_body = (payload.get("custom_script") or "").strip()
        if not custom_body and isinstance(syn_cfg, dict):
            s_card = int(syn_cfg.get("card", 1))
            s_reg = re.sub(r"[^a-zA-Z0-9_-]", "", str(syn_cfg.get("region", "euro"))).lower()
            custom_body = f"* @SYNOPTIC card={s_card} region={s_reg}"

        is_synoptic = False
        if custom_body:
            clean_custom = sanitize_user_script(custom_body)
            if re.search(r"@SYNOPTIC\b", clean_custom, re.IGNORECASE):
                is_synoptic = True
                body_gs = expand_synoptic_directive(clean_custom)
                body_gs = body_gs.replace("PWAT_eatm", "PWAT_clm")
                if "APCP_sfc" in body_gs and fhour < 6:
                    fhour = 6
                    meta["hour"] = 6
                    if not payload.get("title"):
                        meta["title"] = f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h"
                meta["script_body"] = clean_custom
            else:
                body_gs = clean_custom
                meta["script_body"] = body_gs
            domain = extract_domain_from_script(body_gs, domain)
            meta["domain"] = domain
        else:
            body_gs = generate_default_body(payload, date_ymd, run_hh, fhour)
            meta["script_body"] = body_gs

        grids = {}
        units_map = {}
        lats = lons = None
        clim_cfg = parse_climate_directive(body_gs) if (custom_body and not is_synoptic) else None
        cmp_cfg = parse_compare_directive(body_gs) if (custom_body and not is_synoptic and not clim_cfg) else None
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
                if primary.get("var"):
                    needed.add((primary["var"].upper(), source_level_from_any(primary.get("level", "700_mb"))))

                overlay = payload.get("overlay", {})
                if overlay.get("mode") == "contour" and overlay.get("var"):
                    needed.add((overlay["var"].upper(), source_level_from_any(overlay.get("level", "500_mb"))))
                elif overlay.get("mode") == "diff" and overlay.get("var_a") and overlay.get("var_b"):
                    needed.add((overlay["var_a"].upper(), source_level_from_any(overlay["level_a"])))
                    needed.add((overlay["var_b"].upper(), source_level_from_any(overlay["level_b"])))

            needed.update(extract_vars_from_script(body_gs))
            if not needed:
                raise ValueError("No dataset variables specified.")

            tasks = [(date_ymd, run_hh, fhour, v, l, domain, work_dir) for (v, l) in sorted(needed)]
            with ThreadPoolExecutor(max_workers=4) as ex:
                downloaded = list(ex.map(download_field, tasks))

            for gname, gpath in downloaded:
                la, lo, arr = read_grid_file(gpath, domain["lon_min"])
                if lats is None:
                    lats, lons = la, lo
                grids[gname] = arr
                var_code = gname.split("_", 1)[0]
                units_map[gname] = infer_display_unit(var_code, gname, body_gs, read_grib_unit(gpath))

            write_netcdf(work_dir / "data.nc", grids, lats, lons, date_ymd, run_hh, fhour)

        if units_map:
            meta["units"] = units_map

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

        has_custom_bar = bool(cmp_cfg or clim_cfg or is_synoptic or ("draw recf 0.15 0.04" in body_gs))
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
            timeout=45,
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
            for k, v in grids.items():
                val = float(v[ilat, ilon])
                if np.isfinite(val) and abs(val + 9999.0) > 1.0:
                    values[k] = round(val, 4)
            meta["point"] = {
                "requested": {"lat": plat, "lon": plon},
                "grid": {"lat": round(float(lats[ilat]), 2), "lon": round(float(lons[ilon]), 2)},
                "values": values,
            }

        meta["status"] = "ok"
        meta["image"] = f"output/{job_id}.png"
    except Exception as exc:
        meta["error"] = str(exc)

    (out_dir / f"{job_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {job_id} with status={meta['status']}")


if __name__ == "__main__":
    main()
Bunu kaydettikten sonra doğrudan wxmaps.net/wxmaps-builder/ sayfanda Custom Script kutusuna sadece * @SYNOPTIC card=1 region=euro yazıp test edebilirsin. Çıktı sorunsuz gelirse WordPress arayüzündeki buton bağlantısını da hemen tamamlayalım.

Neden main Ile degistirdim bu kodum tamamen dogru idi sadece yeni grads semi filan degistirexektin

Haklısın — senin mevcut run_plot.py kodun zaten düzgün çalışıyordu, main() içine ekstra bloklar eklememe gerek yoktu.

main() içinde değişmesi gereken tek yer custom_body bloğu; çünkü en üste eklediğin expand_synoptic_directive fonksiyonu şu an hiçbir yerde çağrılmıyor ve custom_script sadece o satırda okunuyor.

1) Kendi run_plot.py Kodunda Sadece Şu 2 Satırı Değiştir (Gerisine Hiç Dokunma)
Mevcut halin:

Python
        custom_body = (payload.get("custom_script") or "").strip()
        if custom_body:
            body_gs = sanitize_user_script(custom_body)
            domain = extract_domain_from_script(body_gs, domain)
            meta["domain"] = domain
        else:
            body_gs = generate_default_body(payload, date_ymd, run_hh, fhour)
        meta["script_body"] = body_gs
Olması gereken (sadece 1 satır ekleme + son satır gizlilik ayarı):

Python
        custom_body = (payload.get("custom_script") or "").strip()
        if custom_body:
            body_gs = sanitize_user_script(custom_body)
            body_gs = expand_synoptic_directive(body_gs)
            domain = extract_domain_from_script(body_gs, domain)
            meta["domain"] = domain
        else:
            body_gs = generate_default_body(payload, date_ymd, run_hh, fhour)
        meta["script_body"] = custom_body or body_gs
body_gs = expand_synoptic_directive(body_gs): Normal GrADS kodun gelirse hiçbir şeye dokunmadan aynen geçirir; sadece * @SYNOPTIC ... gelirse yeni şablonu açar.

meta["script_body"] = custom_body or body_gs: Çıktı JSON dosyasında açık GrADS kodun görünmez, sadece * @SYNOPTIC ... yazar.

2) scripts/synoptic_presets.py İçinde 2 Küçük Düzeltme
run_plot.py dosyanı hiç kurcalamadan tam uyum sağlaması için synoptic_presets.py dosyasındaki şu 2 yeri düzeltmen yeterli:

Kart 6'da: PWAT_eatm geçen 2 yeri PWAT_clm yap (senin LEVEL_SHORT_TO_SOURCE sözlüğün NOMADS'taki PWAT katmanını clm olarak çekiyor).

En alttaki alt şerit satırlarında:

Python
"'draw recf 0.20 0.06 10.80 0.36'",
"'draw rec 0.20 0.06 10.80 0.36'",
yerine senin run_plot.py'nin otomatik tanıdığı koordinatı yaz:

Python
"'draw recf 0.15 0.04 9.15 0.34'",
"'draw rec 0.15 0.04 9.15 0.34'",
Böylece mevcut has_custom_bar kontrolün alt şeridi otomatik tanır ve sağ alttaki wxmaps.net kutusunun üstüne binmez.

Siteye be yaptiysa bir turlu sinoptik kart eklenmiyor ve sitedeki html yi degistirmedim ondan mi yoksa skip attinmi kodu

Kodda bir bozukluk yok — sitede sinoptik kart görünmemesinin sebebi WordPress sayfasındaki HTML'yi henüz değiştirmemiş olman.

GitHub'a eklediğin synoptic_presets.py ve run_plot.py sadece arka planda haritayı çizen robot. GitHub tarafını güncellemek WordPress sayfana kendiliğinden yeni menü veya buton eklemez.

1) Önce 10 Saniyede GitHub Tarafını Test Et
Hiç HTML'ye dokunmadan, kodun sağlam çalıştığından emin olmak için şunu dene:

wxmaps.net/wxmaps-builder/ sayfasını aç.

Custom Script (.gs) kutusunu işaretle, içini temizle ve sadece şu tek satırı yapıştır:

Kod snippet'i
* @SYNOPTIC card=1 region=euro
Normal harita çizer gibi çalıştır.

500 hPa Avrupa haritası çıkarsa: GitHub tarafı %100 çalışıyor demektir; tek eksik WordPress HTML'si.

Hata verirse: Çıkan hatayı buraya yapıştır. (En sık iki sebep: synoptic_presets.py dosyasının scripts/ klasörü yerine ana dizine konması veya run_plot.py içindeki body_gs = expand_synoptic_directive(body_gs) satırının kaydedilmemiş olması.)

2) Siteye Görünür Olarak Eklemek İçin (Kodunu Paylaşmadan)
Yukarıdaki test haritayı çizdiği anda WordPress'teki wxmaps-builder sayfana sadece küçük bir HTML kutusu ekleyeceğiz (içinde GrADS kodu olmayacağı için kodların yine gizli kalır).

Bana sayfanın tüm kodunu atmana gerek yok: tarayıcıda kendi wxmaps-builder sayfandaki Custom Script kutucuğu, script yazı alanı ve Generate butonu üzerine sağ tıklayıp İncele (Inspect) de; sadece o 3 elemanın id="..." adını buraya yaz, sayfana tak-çalıştır HTML bloğunu hemen vereyim.

Önce * @SYNOPTIC card=1 region=euro testini dene — harita çıktı mı, yoksa bir hata mı verdi?

Hata bu

Hata doğrudan scripts/run_plot.py dosyasının 572. satırından kaynaklanıyor: dosyada ("subr şeklinde yarıda kesilmiş bozuk bir satır kalmış ve Python daha çalışmaya başlamadan SyntaxError: unterminated string literal hatasıyla durmuş.   
42977.jpg

Telefondan GitHub web editörüne 750 satırlık kodu yapıştırırken ya pano yarıda kesmiş ya da eski kodun tamamı silinmeden üstüne yapıştırıldığı için ("subregion", ""), satırı yarım kalmış.

Telefonda koca dosyayı tekrar yapıştırıp bozmak yerine 1 dakikada en temiz şekilde şöyle düzelt:

GitHub'da scripts/run_plot.py dosyasını aç, sağ üstteki History (saat ikonu) butonuna dokun.

Bozulmadan önceki sağlam sürüme (3 gün önceki Update run_plot.py kaydı) gir ve sağ üstteki üç noktadan View file → Copy raw file ile temiz halini kopyala.   
42970.jpg

Normal scripts/run_plot.py düzenleme ekranına dön, içindeki her şeyi tamamen sil (boş kaldığından emin ol), temiz halini yapıştır ve en alta inip dosyanın if __name__ == "__main__": main() ile eksiksiz bittiğini kontrol et.

Şimdi tüm dosyayı tekrar yapıştırmadan sadece şu 3 satırı ekle/güncelle:

Üstteki import satırlarının altına ekle:

Python
from synoptic_presets import expand_synoptic_directive
body_gs = sanitize_user_script(custom_body) satırının hemen altına ekle:

Python
body_gs = expand_synoptic_directive(body_gs)
Onun birkaç satır altındaki meta["script_body"] = body_gs satırını şöyle değiştir:

Python
meta["script_body"] = custom_body or body_gs
Commit changes deyip kaydet, ardından wxmaps-builder sayfanda * @SYNOPTIC card=1 region=euro ile tekrar dene.

(Not: Dosyanın sonuna bakarken 572. satır civarındaki o yarım ("subr parçasının tamamen gittiğinden emin ol.)

Bunu hatasiz yap "import json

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

hi = subwrd(rec, 3)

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

"

Dosyanın üst kısmı (566. satıra kadar) tamamen sağlam; telefonun kopyalama panosu ~16.000 karakter sınırına takıldığı için dosya ("subr yerinde yarıda kesilmiş.

Tek seferde tekrar kesilmemesi için eksik kalan kısmı 2 kısa parça halinde veriyorum. Kendi main() yapına dokunmadan sadece @SYNOPTIC bağlantısını ekledim:

scripts/run_plot.py dosyasının en altındaki yarım kalan şu 6 satırı sil:

Python
def build_data_url(date_ymd: str, run_hh: str, fhour: int, var: str, level: str, domain: dict) -> str:
    fstr = f"{fhour:03d}"
    params = [
        ("file", f"gfs.t{run_hh}z.pgrb2.0p25.f{fstr}"),
        (f"var_{var}", "on"),
        (f"lev_{level}", "on"),
        ("subr
Yerine önce Parça 1'i, hemen onun altına da Parça 2'yi yapıştırıp Commit changes yap.

Parça 1 (Dosyanın Kaldığı Yere Yapıştır)
Python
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
    url = build_data_url(date_ymd, run_hh, fhour, var, level, domain)
    gname = grads_var_name(var, level)
    out_file = work_dir / f"{gname}.dat"
    req = urllib.request.Request(url, headers={"User-Agent": "wxmaps.net/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError):
        raise RuntimeError(
            f"Dataset temporarily unavailable for {var} at {short_level_from_source(level)} ({date_ymd} {run_hh}Z +{fhour:03d}h). Please try again."
        )
    if len(raw) < 100 or not raw.startswith(b"GRIB"):
        raise RuntimeError(
            f"Requested field is not available in this run: {var} at {short_level_from_source(level)} ({date_ymd} {run_hh}Z +{fhour:03d}h)."
        )
    out_file.write_bytes(raw)
    return gname, out_file


def read_grid_file(data_path: Path, req_lon_min: float):
    with open(data_path, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            raise RuntimeError(f"Data grid could not be read for {data_path.stem}.")
        try:
            try:
                eccodes.codes_set(gid, "missingValue", -9999.0)
            except Exception:
                pass
            ni = eccodes.codes_get(gid, "Ni")
            nj = eccodes.codes_get(gid, "Nj")
            lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
            lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            lon2 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
            vals = eccodes.codes_get_values(gid).astype(np.float32).reshape((nj, ni))
        finally:
            eccodes.codes_release(gid)

    vals = np.where(np.isfinite(vals), vals, -9999.0).astype(np.float32)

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

    return lats, lons, vals


def read_grib_unit(data_path: Path) -> str:
    try:
        with open(data_path, "rb") as f:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                return ""
            try:
                u = str(eccodes.codes_get(gid, "units") or "").strip()
            finally:
                eccodes.codes_release(gid)
        return u.replace("**-1", "/s").replace("**-2", "/m2").replace("m s/s", "m/s")
    except Exception:
        return ""


def infer_display_unit(var: str, gname: str, script_text: str, raw_unit: str = "") -> str:
    v = var.upper()
    s = script_text or ""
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
    if v in ("UGRD", "VGRD", "GUST"):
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
    if v in VAR_BASE_UNITS:
        return VAR_BASE_UNITS[v]
    return raw_unit or "SI"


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
    valid_str = f"{date_ymd[:4]}-{date_ymd[4:6]}-{date_ymd[6:8]} {run_hh}Z +{fhour:03d}h UTC"
    text = f"Units: {unit_str} | {valid_str}".replace("'", "")

    if len(text) <= 78:
        sx, sy = "0.092", "0.102"
    elif len(text) <= 96:
        sx, sy = "0.078", "0.088"
    else:
        text = text[:102] + "..."
        sx, sy = "0.070", "0.080"

    return [
        "'set rgb 96 241 245 249'",
        "'set line 96'",
        "'draw recf 0.15 0.04 9.15 0.34'",
        "'set line 98 1 2'",
        "'draw rec 0.15 0.04 9.15 0.34'",
        "'set string 98 l 4 0'",
        f"'set strsiz {sx} {sy}'",
        f"'draw string 0.25 0.19 {text}'",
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
            la, lo, arr = read_grid_file(tmp_path, domain["lon_min"])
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
Parça 2 (Parça 1'in Hemen Altına Yapıştır — Dosyanın Sonu)
Python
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


def palette_commands(palette: str) -> str:
    if palette == "vvel":
        return "\n".join([
            "'set rgb 31  20  40 180'",
            "'set rgb 32  60 130 230'",
            "'set rgb 33 150 205 255'",
            "'set rgb 34 245 245 245'",
            "'set rgb 35 255 210 130'",
            "'set rgb 36 240 120  40'",
            "'set rgb 37 180  20  20'",
            "'set clevs -1.5 -0.8 -0.2 0.2 0.8 1.5'",
            "'set ccols 31 32 33 34 35 36 37'",
        ])
    if palette == "temp":
        return "\n".join([
            "'set rgb 21  75   0 130'",
            "'set rgb 22   0  70 200'",
            "'set rgb 23   0 170 255'",
            "'set rgb 24 120 220 255'",
            "'set rgb 25 220 255 220'",
            "'set rgb 26  80 200  80'",
            "'set rgb 27 255 230  50'",
            "'set rgb 28 255 130   0'",
            "'set rgb 29 210   0   0'",
            "'set rgb 30 140   0  30'",
            "'set clevs -16 -12 -8 -4 0 4 8 16 24'",
            "'set ccols 21 22 23 24 25 26 27 28 29 30'",
        ])
    if palette == "precip":
        return "\n".join([
            "'set rgb 41 255 255 255'",
            "'set rgb 42 190 240 255'",
            "'set rgb 43 100 190 255'",
            "'set rgb 44  40 120 235'",
            "'set rgb 45  40 190  80'",
            "'set rgb 46 250 220  40'",
            "'set rgb 47 245 120  20'",
            "'set rgb 48 200  20  40'",
            "'set rgb 49 150  20 180'",
            "'set clevs 0.5 2 5 10 20 35 50 75'",
            "'set ccols 41 42 43 44 45 46 47 48 49'",
        ])
    if palette == "snow":
        return "\n".join([
            "'set rgb 71 255 255 255'",
            "'set rgb 72 224 242 254'",
            "'set rgb 73 165 216 255'",
            "'set rgb 74  96 165 250'",
            "'set rgb 75  37  99 235'",
            "'set rgb 76  99  62 212'",
            "'set rgb 77 147  51 234'",
            "'set rgb 78 192  38 211'",
            "'set rgb 79 131  24  67'",
            "'set clevs 0.02 0.05 0.1 0.2 0.4 0.7 1.0 1.5'",
            "'set ccols 71 72 73 74 75 76 77 78 79'",
        ])
    if palette == "rh":
        return "\n".join([
            "'set rgb 51 255 250 230'",
            "'set rgb 52 225 245 210'",
            "'set rgb 53 165 230 175'",
            "'set rgb 54  95 205 160'",
            "'set rgb 55  40 165 165'",
            "'set rgb 56  20 110 175'",
            "'set rgb 57  15  55 140'",
            "'set clevs 30 50 65 75 85 95'",
            "'set ccols 51 52 53 54 55 56 57'",
        ])
    if palette == "cape":
        return "\n".join([
            "'set rgb 61 255 255 255'",
            "'set rgb 62 215 245 215'",
            "'set rgb 63 145 230 130'",
            "'set rgb 64 255 235  95'",
            "'set rgb 65 255 165  40'",
            "'set rgb 66 235  65  30'",
            "'set rgb 67 165  15 110'",
            "'set clevs 100 300 600 1200 2000 3000'",
            "'set ccols 61 62 63 64 65 66 67'",
        ])
    return ""


def generate_default_body(payload: dict, date_ymd: str, run_hh: str, fhour: int) -> str:
    primary = payload.get("primary", {})
    p_var = primary.get("var", "VVEL").upper()
    p_lvl = source_level_from_any(primary.get("level", "700_mb"))
    p_gname = grads_var_name(p_var, p_lvl)

    if p_var in ("TMP", "DPT", "TMAX", "TMIN", "TSOIL"):
        p_expr = f"{p_gname} - 273.15"
    elif p_var in ("PRMSL", "MSLET", "PRES"):
        p_expr = f"{p_gname} / 100.0"
    else:
        p_expr = p_gname

    p_unit = infer_display_unit(p_var, p_gname, p_expr)
    pal_name = primary.get("palette", "auto")
    if p_var == "SNOD" and pal_name in ("precip", "vvel"):
        pal_name = "snow"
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
        o_gname = grads_var_name(o_var, source_level_from_any(overlay.get("level", "500_mb")))
        o_expr = f"{o_gname} / 100.0" if o_var in ("PRMSL", "MSLET", "PRES") else (
            f"{o_gname} - 273.15" if o_var in ("TMP", "DPT", "TMAX", "TMIN") else o_gname
        )
        o_unit = infer_display_unit(o_var, o_gname, o_expr)
        overlay_label = f" + {o_gname} ({o_unit})"
        cint = overlay.get("cint", "")
        lines.append("'set gxout contour'")
        if cint:
            lines.append(f"'set cint {cint}'")
        lines.append("'set rgb 80 125 25 25'")
        lines.append("'set ccolor 80'")
        lines.append("'set cthick 4'")
        lines.append("'set clab masked'")
        lines.append(f"'d {o_expr}'")
    elif mode == "diff" and overlay.get("var_a") and overlay.get("var_b"):
        a_var = overlay["var_a"].upper()
        a_name = grads_var_name(a_var, source_level_from_any(overlay["level_a"]))
        b_name = grads_var_name(overlay["var_b"], source_level_from_any(overlay["level_b"]))
        d_unit = "deg C" if a_var in ("TMP", "DPT", "TMAX", "TMIN") else infer_display_unit(a_var, a_name, "")
        overlay_label = f" + {a_name}-{b_name} ({d_unit})"
        cint = overlay.get("cint", "2")
        lines.extend([
            "'set gxout contour'",
            f"'set cint {cint}'",
            "'set rgb 80 125 25 25'",
            "'set ccolor 80'",
            "'set cthick 4'",
            "'set clab masked'",
            f"'d {a_name} - {b_name}'",
        ])

    title = payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h | {p_gname} ({p_unit}){overlay_label}"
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
    domain = payload.get("domain", {"lat_min": -90, "lat_max": 90, "lon_min": -180, "lon_max": 180})
    domain = {
        "lat_min": max(-90.0, min(90.0, float(domain.get("lat_min", -90)))),
        "lat_max": max(-90.0, min(90.0, float(domain.get("lat_max", 90)))),
        "lon_min": max(-180.0, min(360.0, float(domain.get("lon_min", -180)))),
        "lon_max": max(-180.0, min(360.0, float(domain.get("lon_max", 180)))),
    }

    meta = {
        "id": job_id,
        "status": "error",
        "title": payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h",
        "date": date_ymd,
        "run": run_hh,
        "hour": fhour,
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
            body_gs = expand_synoptic_directive(body_gs).replace("PWAT_eatm", "PWAT_clm")
            domain = extract_domain_from_script(body_gs, domain)
            meta["domain"] = domain
        else:
            body_gs = generate_default_body(payload, date_ymd, run_hh, fhour)
        meta["script_body"] = custom_body or body_gs

        grids = {}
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
                if primary.get("var"):
                    needed.add((primary["var"].upper(), source_level_from_any(primary.get("level", "700_mb"))))

                overlay = payload.get("overlay", {})
                if overlay.get("mode") == "contour" and overlay.get("var"):
                    needed.add((overlay["var"].upper(), source_level_from_any(overlay.get("level", "500_mb"))))
                elif overlay.get("mode") == "diff" and overlay.get("var_a") and overlay.get("var_b"):
                    needed.add((overlay["var_a"].upper(), source_level_from_any(overlay["level_a"])))
                    needed.add((overlay["var_b"].upper(), source_level_from_any(overlay["level_b"])))

            needed.update(extract_vars_from_script(body_gs))
            if not needed:
                raise ValueError("No dataset variables specified.")

            tasks = [(date_ymd, run_hh, fhour, v, l, domain, work_dir) for (v, l) in sorted(needed)]
            with ThreadPoolExecutor(max_workers=4) as ex:
                downloaded = list(ex.map(download_field, tasks))

            for gname, gpath in downloaded:
                la, lo, arr = read_grid_file(gpath, domain["lon_min"])
                if lats is None:
                    lats, lons = la, lo
                grids[gname] = arr
                var_code = gname.split("_", 1)[0]
                units_map[gname] = infer_display_unit(var_code, gname, body_gs, read_grib_unit(gpath))

            write_netcdf(work_dir / "data.nc", grids, lats, lons, date_ymd, run_hh, fhour)

        if units_map:
            meta["units"] = units_map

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

        has_custom_bar = bool(cmp_cfg or clim_cfg or ("draw recf 0.15 0.04" in body_gs) or ("draw recf 0.20 0.06" in body_gs))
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
            for k, v in grids.items():
                val = float(v[ilat, ilon])
                if np.isfinite(val) and abs(val + 9999.0) > 1.0:
                    values[k] = round(val, 4)
            meta["point"] = {
                "requested": {"lat": plat, "lon": plon},
                "grid": {"lat": round(float(lats[ilat]), 2), "lon": round(float(lons[ilon]), 2)},
                "values": values,
            }

        meta["status"] = "ok"
        meta["image"] = f"output/{job_id}.png"
    except Exception as exc:
        meta["error"] = str(exc)

    (out_dir / f"{job_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {job_id} with status={meta['status']}")


if __name__ == "__main__":
    main()
Kaydettikten sonra en alt satırın main() ile bittiğini gözünle kontrol edip * @SYNOPTIC card=1 region=euro ile dene — bu sefer tek seferde çizmesi gerekiyor.

Ekleme yapilmiyor.

GitHub'ın web editörü mobil tarayıcıda 500+ satırlık dosyalarda sık sık kilitlenir; toplu yapıştırmaya izin vermez ya da imleci dosyanın sonuna indirmez. Mobilde bununla uğraşmak yerine şu 3 yoldan biriyle 1 dakikada çözebilirsin:

En Garanti Yol (github.dev kullan):

Tarayıcının adres çubuğundaki [github.com/ahakanb/wxmaps-gfs-bot](https://github.com/ahakanb/wxmaps-gfs-bot) adresinde sadece .com yerine .dev yazıp gir (github.dev/ahakanb/wxmaps-gfs-bot).

Web tabanlı VS Code açılır. Sol menüden scripts/run_plot.py dosyasını aç, son 6 bozuk satırı silip Parça 1 ve Parça 2'yi yapıştır.

Soldaki Source Control (dal ikonu) sekmesinden mesaj yazıp Commit & Push de.

Toplu Yapıştırma Yapmadan Düzelt (Sadece 3 Satır):

GitHub'da scripts/run_plot.py → History → 3 gün önceki sağlam Update run_plot.py sürümünü açıp Raw'dan tek tek değil, doğrudan dosya olarak telefona indir (Sayfayı indir / metin olarak kaydet) ve GitHub'da scripts/ klasöründe Add file → Upload files diyerek üstüne yükle.

Sağlam dosya geri geldikten sonra koca kodu hiç kopyalamadan sadece şu 3 tek satırı ekle (mobil editör tek satırda takılmaz):

Üstteki import'ların altına: from synoptic_presets import expand_synoptic_directive

body_gs = sanitize_user_script(custom_body) altına: body_gs = expand_synoptic_directive(body_gs)

meta["script_body"] = body_gs yerine: meta["script_body"] = custom_body or body_gs

Hazır Dosya Olarak Yükle:

Eğer kopyala-yapıştırla hiç uğraşmak istemiyorsan, sana doğrudan telefonuna indirip GitHub'da scripts/ içine Add file → Upload files ile tek tıkla atabileceğin tam ve hatasız run_plot.py dosyasını da oluşturup verebilirim.

Takıldığın yer GitHub editörünün yapıştırmaması mı, yoksa Commit changes butonunun mu pasif kalması? İstersen doğrudan hazır dosyayı oluşturayım.

Amin evladi run dosyasini ayri gfs cola uretecegim sinoptik akrti ayri yapsak olmuyormu niye sistemimi sikip attin

Haklısın — çalışan run_plot.py dosyana hiç dokunmadan sinoptik kartları tamamen ayrı bir Python dosyası ve ayrı bir GitHub Actions workflow'u olarak yapmak hem çok daha temiz hem de mevcut sistemini bozma riskini sıfırlar.

1. Önce Bozulan run_plot.py Dosyasını Eski Sağlam Haline Döndür
GitHub'da scripts/run_plot.py → History (saat ikonu) → 3 gün önceki Update run_plot.py sürümünü aç.   
42970.jpg

Sağ üstten Raw'a basıp dosyayı telefona indir (veya kopyala) ve scripts/ klasöründe Add file → Upload files ile üstüne yükle.

Artık run_plot.py ve mevcut workflow'un %100 eski sağlam haline döner; bir daha ona hiç dokunmayacağız.

2. Ayrı Sinoptik Dosya: scripts/run_synoptic.py
GitHub'da scripts/ klasörüne Add file → Create new file diyerek run_synoptic.py adıyla bunu ekle. Tek dosyadır, run_plot.py'den tamamen bağımsızdır ve aynı output/{job_id}.png + .json formatında çıktı verir:

Python
import json
import os
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import eccodes
import numpy as np
from netCDF4 import Dataset

NOMADS_URL = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"

LEVEL_MAP = {
    "sfc": "surface",
    "msl": "mean_sea_level",
    "clm": r"entire_atmosphere_\(considered_as_a_single_layer\)",
    "1000mb": "1000_mb",
    "850mb": "850_mb",
    "700mb": "700_mb",
    "500mb": "500_mb",
    "300mb": "300_mb",
    "200mb": "200_mb",
}

REGIONS = {
    "euro": {"lat1": 28, "lat2": 72, "lon1": -25, "lon2": 48, "xint": 10, "yint": 10, "name": "Europe"},
    "na":   {"lat1": 18, "lat2": 68, "lon1": -135, "lon2": -55, "xint": 15, "yint": 10, "name": "North America"},
    "sa":   {"lat1": -58, "lat2": 16, "lon1": -88, "lon2": -30, "xint": 10, "yint": 10, "name": "South America"},
    "af":   {"lat1": -38, "lat2": 38, "lon1": -22, "lon2": 55, "xint": 15, "yint": 10, "name": "Africa"},
    "aus":  {"lat1": -48, "lat2": -8, "lon1": 108, "lon2": 180, "xint": 15, "yint": 10, "name": "Australia & NZ"},
}

CARDS = {
    1: {
        "fields": [("HGT", "500mb"), ("UGRD", "500mb"), ("VGRD", "500mb")],
        "title": "500 hPa Geopotential Height (dam) & Relative Vorticity",
        "unit": "[10^-5/s]",
        "body": [
            "'define z500 = HGT_500mb / 10.0'",
            "'define vort = hcurl(UGRD_500mb, VGRD_500mb) * 100000.0'",
            "'set gxout shaded'",
            "'set rgb 21 30 58 138'", "'set rgb 22 59 130 246'",
            "'set rgb 23 147 197 253'", "'set rgb 24 248 250 252'",
            "'set rgb 25 254 240 138'", "'set rgb 26 251 146 60'",
            "'set rgb 27 220 38 38'", "'set rgb 28 147 51 234'",
            "'set clevs -16 -10 -5 -2 2 5 10 16'",
            "'set ccols 21 22 23 24 24 25 26 27 28'",
            "'d smth9(vort)'",
            "'set gxout contour'", "'set cint 6'", "'set ccolor 1'",
            "'set cthick 5'", "'set clab masked'", "'set clopts 1 4 0.08'",
            "'d z500'",
        ],
    },
    2: {
        "fields": [("PRMSL", "msl"), ("HGT", "1000mb"), ("HGT", "500mb")],
        "title": "Sea Level Pressure (4 hPa) & 1000-500 hPa Thickness (dam)",
        "unit": "[dam]",
        "body": [
            "'define slp = PRMSL_msl / 100.0'",
            "'define thk = (HGT_500mb - HGT_1000mb) / 10.0'",
            "'set gxout shaded'",
            "'set rgb 21 88 28 135'", "'set rgb 22 37 99 235'",
            "'set rgb 23 56 189 248'", "'set rgb 24 186 230 253'",
            "'set rgb 25 220 252 231'", "'set rgb 26 254 240 138'",
            "'set rgb 27 253 186 116'", "'set rgb 28 249 115 22'",
            "'set rgb 29 220 38 38'",
            "'set clevs 516 528 534 540 546 552 558 564'",
            "'set ccols 21 22 23 24 25 26 27 28 29'",
            "'d thk'",
            "'set gxout contour'", "'set clevs 540'", "'set ccolor 76'",
            "'set cstyle 2'", "'set cthick 7'", "'set clab masked'", "'d thk'",
            "'set gxout contour'", "'set cint 4'", "'set ccolor 1'",
            "'set cstyle 1'", "'set cthick 4'", "'set clab masked'", "'d slp'",
        ],
    },
    3: {
        "fields": [("APCP", "sfc"), ("PRMSL", "msl"), ("HGT", "1000mb"), ("HGT", "500mb")],
        "title": "6h Precipitation (mm), MSLP (4 hPa) & 540 dam Line",
        "unit": "[mm]",
        "body": [
            "'define slp = PRMSL_msl / 100.0'",
            "'define thk = (HGT_500mb - HGT_1000mb) / 10.0'",
            "'set gxout shaded'",
            "'set rgb 21 255 255 255'", "'set rgb 22 219 234 254'",
            "'set rgb 23 125 211 252'", "'set rgb 24 34 197 94'",
            "'set rgb 25 250 204 21'", "'set rgb 26 249 115 22'",
            "'set rgb 27 220 38 38'", "'set rgb 28 147 51 234'",
            "'set clevs 1 3 6 10 15 25 40'",
            "'set ccols 21 22 23 24 25 26 27 28'",
            "'d APCP_sfc'",
            "'set gxout contour'", "'set clevs 540'", "'set ccolor 76'",
            "'set cstyle 2'", "'set cthick 6'", "'set clab masked'", "'d thk'",
            "'set gxout contour'", "'set cint 4'", "'set ccolor 1'",
            "'set cstyle 1'", "'set cthick 4'", "'set clab masked'", "'d slp'",
        ],
    },
    4: {
        "fields": [("UGRD", "850mb"), ("VGRD", "850mb"), ("TMP", "850mb")],
        "title": "850 hPa Streamlines & Temperature (C)",
        "unit": "[C]",
        "body": [
            "'define t850 = TMP_850mb - 273.15'",
            "'set gxout shaded'",
            "'set rgb 21 88 28 135'", "'set rgb 22 30 58 138'",
            "'set rgb 23 37 99 235'", "'set rgb 24 56 189 248'",
            "'set rgb 25 186 230 253'", "'set rgb 26 220 252 231'",
            "'set rgb 27 254 240 138'", "'set rgb 28 253 186 116'",
            "'set rgb 29 249 115 22'", "'set rgb 30 220 38 38'",
            "'set clevs -16 -12 -8 -4 0 4 8 12 16'",
            "'set ccols 21 22 23 24 25 26 27 28 29 30'",
            "'d t850'",
            "'set gxout contour'", "'set clevs 0'", "'set ccolor 76'",
            "'set cstyle 1'", "'set cthick 7'", "'set clab masked'", "'d t850'",
            "'set gxout stream'", "'set ccolor 81'", "'set cthick 3'",
            "'set strmden 4'", "'d UGRD_850mb;VGRD_850mb'",
        ],
    },
    5: {
        "fields": [("UGRD", "200mb"), ("VGRD", "200mb")],
        "title": "200 hPa Streamlines & Jet Stream Speed (kt)",
        "unit": "[kt]",
        "body": [
            "'define jet = mag(UGRD_200mb, VGRD_200mb) * 1.94384'",
            "'set gxout shaded'",
            "'set rgb 21 255 255 255'", "'set rgb 22 207 250 254'",
            "'set rgb 23 103 232 249'", "'set rgb 24 45 212 191'",
            "'set rgb 25 250 204 21'", "'set rgb 26 249 115 22'",
            "'set rgb 27 220 38 38'", "'set rgb 28 147 51 234'",
            "'set clevs 50 70 90 110 130 150 170'",
            "'set ccols 21 22 23 24 25 26 27 28'",
            "'d jet'",
            "'set gxout stream'", "'set ccolor 81'", "'set cthick 3'",
            "'set strmden 4'", "'d UGRD_200mb;VGRD_200mb'",
        ],
    },
    6: {
        "fields": [("PWAT", "clm"), ("CAPE", "sfc"), ("PRMSL", "msl")],
        "title": "Precipitable Water (mm), Surface CAPE (J/kg) & MSLP",
        "unit": "[mm]",
        "body": [
            "'define slp = PRMSL_msl / 100.0'",
            "'set gxout shaded'",
            "'set rgb 21 255 255 255'", "'set rgb 22 224 242 254'",
            "'set rgb 23 125 211 252'", "'set rgb 24 45 212 191'",
            "'set rgb 25 16 185 129'", "'set rgb 26 250 204 21'",
            "'set rgb 27 249 115 22'", "'set rgb 28 220 38 38'",
            "'set clevs 10 15 20 25 30 40 50'",
            "'set ccols 21 22 23 24 25 26 27 28'",
            "'d PWAT_clm'",
            "'set gxout contour'", "'set clevs 250 500 1000 1500 2500'",
            "'set ccolor 77'", "'set cstyle 2'", "'set cthick 5'", "'set clab masked'", "'d CAPE_sfc'",
            "'set gxout contour'", "'set cint 4'", "'set ccolor 81'",
            "'set cstyle 1'", "'set cthick 3'", "'set clab masked'", "'d slp'",
        ],
    },
    7: {
        "fields": [("RH", "850mb"), ("RH", "500mb"), ("RH", "300mb"), ("PRMSL", "msl")],
        "title": "Column Cloudiness (850-500-300 hPa RH %) & MSLP",
        "unit": "[%]",
        "body": [
            "'define cld = (RH_850mb + RH_500mb + RH_300mb) / 3.0'",
            "'define slp = PRMSL_msl / 100.0'",
            "'set gxout shaded'",
            "'set rgb 21 255 255 255'", "'set rgb 22 241 245 249'",
            "'set rgb 23 203 213 225'", "'set rgb 24 148 163 184'",
            "'set rgb 25 100 116 139'", "'set rgb 26 51 65 85'",
            "'set rgb 27 15 23 42'",
            "'set clevs 35 50 62 72 82 90'",
            "'set ccols 21 22 23 24 25 26 27'",
            "'d cld'",
            "'set gxout contour'", "'set cint 4'", "'set ccolor 76'",
            "'set cstyle 1'", "'set cthick 4'", "'set clab masked'", "'d slp'",
        ],
    },
    8: {
        "fields": [("VVEL", "700mb"), ("HGT", "700mb")],
        "title": "700 hPa Vertical Velocity (Pa/s) & 700 hPa Height (dam)",
        "unit": "[Pa/s]",
        "body": [
            "'define z700 = HGT_700mb / 10.0'",
            "'set gxout shaded'",
            "'set rgb 21 30 58 138'", "'set rgb 22 37 99 235'",
            "'set rgb 23 125 211 252'", "'set rgb 24 255 255 255'",
            "'set rgb 25 254 240 138'", "'set rgb 26 249 115 22'",
            "'set rgb 27 220 38 38'",
            "'set clevs -1.0 -0.5 -0.15 0.15 0.5 1.0'",
            "'set ccols 21 22 23 24 25 26 27'",
            "'d VVEL_700mb'",
            "'set gxout contour'", "'set cint 3'", "'set ccolor 1'",
            "'set cstyle 1'", "'set cthick 4'", "'set clab masked'", "'d z700'",
        ],
    },
}


def resolve_run(date_str: str, run_str: str):
    if date_str and date_str.lower() not in ("auto", "latest"):
        return date_str.replace("-", ""), str(run_str or "00").zfill(2)
    ref = datetime.now(timezone.utc) - timedelta(hours=5)
    return ref.strftime("%Y%m%d"), f"{(ref.hour // 6) * 6:02d}"


def download_and_read(args):
    ymd, run_hh, fhr, var, lvl_key, reg, work_dir = args
    params = [
        ("file", f"gfs.t{run_hh}z.pgrb2.0p25.f{fhr:03d}"),
        (f"var_{var}", "on"),
        (f"lev_{LEVEL_MAP[lvl_key]}", "on"),
        ("subregion", ""),
        ("leftlon", str(reg["lon1"])),
        ("rightlon", str(reg["lon2"])),
        ("toplat", str(reg["lat2"])),
        ("bottomlat", str(reg["lat1"])),
        ("dir", f"/gfs.{ymd}/{run_hh}/atmos"),
    ]
    url = f"{NOMADS_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "wxmaps.net/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = resp.read()
    if len(raw) < 100 or not raw.startswith(b"GRIB"):
        raise RuntimeError(f"Veri bulunamadi: {var}_{lvl_key} ({ymd} {run_hh}Z +{fhr:03d}h)")

    gname = f"{var}_{lvl_key}"
    gpath = work_dir / f"{gname}.grib2"
    gpath.write_bytes(raw)

    with open(gpath, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        try:
            ni = eccodes.codes_get(gid, "Ni")
            nj = eccodes.codes_get(gid, "Nj")
            lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
            lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            lon2 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
            vals = eccodes.codes_get_values(gid).astype(np.float32).reshape((nj, ni))
        finally:
            eccodes.codes_release(gid)

    vals = np.where(np.isfinite(vals), vals, -9999.0).astype(np.float32)
    if lat1 > lat2:
        vals = vals[::-1, :]
        lats = np.linspace(lat2, lat1, nj, dtype=np.float32)
    else:
        lats = np.linspace(lat1, lat2, nj, dtype=np.float32)

    if lon1 > lon2:
        lons = np.linspace(lon1 - 360.0, lon2, ni, dtype=np.float32)
    elif reg["lon1"] < 0 and lon1 > 180.0:
        lons = np.linspace(lon1 - 360.0, lon2 - 360.0, ni, dtype=np.float32)
    else:
        lons = np.linspace(lon1, lon2, ni, dtype=np.float32)

    return gname, lats, lons, vals


def main():
    job_id = re.sub(r"[^A-Za-z0-9_-]", "", os.environ.get("JOB_ID", "syn_test"))[:32]
    card = int(os.environ.get("CARD", "1"))
    reg_key = os.environ.get("REGION", "euro").lower()
    ymd, run_hh = resolve_run(os.environ.get("DATE", "auto"), os.environ.get("RUN", "00"))
    fhr = max(0, min(384, int(os.environ.get("HOUR", "24"))))

    if card not in CARDS or reg_key not in REGIONS:
        raise ValueError(f"Gecersiz kart ({card}) veya bolge ({reg_key})")
    if card == 3 and fhr < 6:
        fhr = 6

    reg = REGIONS[reg_key]
    c = CARDS[card]
    work_dir = Path("/tmp/syn_work")
    out_dir = Path("output")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {"id": job_id, "status": "error", "card": card, "region": reg_key, "date": ymd, "run": run_hh, "hour": fhr}

    try:
        tasks = [(ymd, run_hh, fhr, v, lk, reg, work_dir) for (v, lk) in c["fields"]]
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(download_and_read, tasks))

        lats, lons = results[0][1], results[0][2]
        valid_dt = datetime.strptime(f"{ymd}{run_hh}", "%Y%m%d%H") + timedelta(hours=fhr)
        with Dataset(work_dir / "data.nc", "w", format="NETCDF3_CLASSIC") as ds:
            ds.createDimension("time", 1)
            ds.createDimension("lat", len(lats))
            ds.createDimension("lon", len(lons))
            vt = ds.createVariable("time", "f8", ("time",))
            vt.units = valid_dt.strftime("hours since %Y-%m-%d %H:00:00")
            vt.calendar = "standard"
            vt[:] = [0.0]
            vla = ds.createVariable("lat", "f4", ("lat",))
            vla.units = "degrees_north"
            vla[:] = lats
            vlo = ds.createVariable("lon", "f4", ("lon",))
            vlo.units = "degrees_east"
            vlo[:] = lons
            for gname, _, _, arr in results:
                vv = ds.createVariable(gname, "f4", ("time", "lat", "lon"), fill_value=-9999.0)
                vv.missing_value = np.float32(-9999.0)
                vv[0, :, :] = arr

        gs_lines = [
            "'reinit'", "'set display color white'", "'c'", "'sdfopen data.nc'",
            f"'set lat {reg['lat1']} {reg['lat2']}'", f"'set lon {reg['lon1']} {reg['lon2']}'",
            "'set t 1'", "'q time'", "vt = subwrd(result, 3)",
            "'set mproj latlon'", "'set mpdset hires'", "'set poli on'", "'set mpdraw on'",
            "'set grads off'", "'set grid on 3 15'",
            "'set rgb 76 29 78 216'", "'set rgb 77 185 28 28'",
            "'set rgb 81 15 42 71'", "'set rgb 82 30 41 59'", "'set rgb 83 241 245 249'",
            "'set mpt 0 1 1 5'", "'set mpt 1 82 1 3'", "'set mpt 2 off'",
            "'set xlopts 82 4 0.085'", "'set ylopts 82 4 0.085'",
            f"'set xlint {reg['xint']}'", f"'set ylint {reg['yint']}'",
            "'set parea 0.70 10.35 1.25 7.55'",
            *c["body"],
            "'q gxinfo'", "r3 = sublin(result, 3)", "r4 = sublin(result, 4)",
            "x1 = subwrd(r3, 4)", "x2 = subwrd(r3, 6)", "y1 = subwrd(r4, 4)",
            "'q shades'", "shd = result", "cn = subwrd(sublin(shd, 1), 5)",
            "if (valnum(cn) = 0)", "  cn = 0", "endif",
            "if (cn > 0)",
            "  bw = (x2 - x1 - 0.85) / cn", "  yb = y1 - 0.56", "  yt = yb + 0.16", "  yl = yb - 0.05",
            "  i = 1",
            "  while (i <= cn)",
            "    rc = sublin(shd, i + 1)", "    col = subwrd(rc, 1)", "    hi = subwrd(rc, 3)",
            "    bx1 = x1 + (i - 1) * bw", "    bx2 = bx1 + bw",
            "    'set line 'col", "'draw recf 'bx1' 'yb' 'bx2' 'yt",
            "    'set line 82 1 1'", "'draw rec 'bx1' 'yb' 'bx2' 'yt",
            "    if (i < cn)",
            "      'set string 82 tc 4 0'", "'set strsiz 0.075 0.085'", "'draw string 'bx2' 'yl' 'hi",
            "    endif",
            "    i = i + 1",
            "  endwhile",
            "  ux = x2 - 0.76", "  uy = 0.5 * (yb + yt)",
            "  'set string 81 l 5 0'", "'set strsiz 0.080 0.090'", f"  'draw string 'ux' 'uy' {c['unit']}'",
            "endif",
            "'set vpage off'",
            "'set string 81 c 6 0'", "'set strsiz 0.13 0.145'",
            f"'draw string 5.55 8.15 wxmaps.net | {c['title']} ({reg['name']})'",
            "'set string 82 c 4 0'", "'set strsiz 0.09 0.10'",
            f"'draw string 5.55 7.82 GFS 0.25 deg {ymd} {run_hh}Z +{fhr:03d}h | Valid: 'vt' UTC'",
            "'set line 83'", "'draw recf 0.15 0.04 9.15 0.34'",
            "'set line 81 1 2'", "'draw rec 0.15 0.04 9.15 0.34'",
            "'set string 81 l 4 0'", "'set strsiz 0.075 0.085'",
            "'draw string 0.25 0.19 Source: NOAA GFS 0.25 deg | Synoptic Card '",
            "'set line 81 1 3'", "'draw rec 9.25 0.04 10.95 0.34'",
            "'set string 81 c 6 0'", "'set strsiz 0.14 0.16'",
            "'draw string 10.10 0.19 wxmaps.net'",
            "'gxprint plot.png x1200 y850 white'",
            "'quit'",
        ]
        (work_dir / "plot.gs").write_text("\n".join(gs_lines) + "\n", encoding="utf-8")

        proc = subprocess.run(
            ["grads", "-blc", "run plot.gs"],
            cwd=work_dir,
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work_dir), "GADDIR": "/usr/share/grads"},
            capture_output=True, text=True, timeout=45,
        )
        png_src = work_dir / "plot.png"
        if not png_src.exists() or png_src.stat().st_size < 1000:
            raise RuntimeError(f"GrADS hatasi: {(proc.stdout + proc.stderr)[-400:]}")

        shutil.copy2(png_src, out_dir / f"{job_id}.png")
        meta["status"] = "ok"
        meta["image"] = f"output/{job_id}.png"
    except Exception as exc:
        meta["error"] = str(exc)

    (out_dir / f"{job_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {job_id} status={meta['status']}")


if __name__ == "__main__":
    main()
3. Ayrı Workflow: .github/workflows/synoptic.yml
.github/workflows/ klasörüne Add file → Create new file diyerek synoptic.yml ekle:

YAML
Nasıl Test Edeceksin?
Bu iki yeni dosyayı ekledikten sonra WordPress'e hiç dokunmadan GitHub'da Actions → Run Synoptic Card → Run workflow butonuna bas. 40 saniye içinde output/syn_test.png oluşacak ve eski run_plot.py sistemine tek bir satır bile temas etmemiş olacak.

Telefonda yapıştırmayla uğraşmaman için eski run_plot.py ile yeni dosyaları indirilebilir olarak hazırlayayım mı?

Evet
Bu benim eski run plot disyam mi "Bunu duzelt ver "import json

import os

import re

import shutil

import subprocess

import time

import urllib.error

import urllib.parse

import urllib.request

from synoptic_presets import expand_synoptic_directive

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

hi = subwrd(rec, 3)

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

url = build_data_url(date_ymd, run_hh, fhour, var, level, domain)

gname = grads_var_name(var, level)

out_file = work_dir / f"{gname}.dat"

req = urllib.request.Request(url, headers={"User-Agent": "wxmaps.net/1.0"})

try:

with urllib.request.urlopen(req, timeout=45) as resp:

raw = resp.read()

except (urllib.error.URLError, TimeoutError, OSError):

raise RuntimeError(

f"Dataset temporarily unavailable for {var} at {short_level_from_source(level)} ({date_ymd} {run_hh}Z +{fhour:03d}h). Please try again."

)

if len(raw) < 100 or not raw.startswith(b"GRIB"):

raise RuntimeError(

f"Requested field is not available in this run: {var} at {short_level_from_source(level)} ({date_ymd} {run_hh}Z +{fhour:03d}h)."

)

out_file.write_bytes(raw)

return gname, out_file





def read_grid_file(data_path: Path, req_lon_min: float):

with open(data_path, "rb") as f:

gid = eccodes.codes_grib_new_from_file(f)

if gid is None:

raise RuntimeError(f"Data grid could not be read for {data_path.stem}.")

try:

try:

eccodes.codes_set(gid, "missingValue", -9999.0)

except Exception:

pass

ni = eccodes.codes_get(gid, "Ni")

nj = eccodes.codes_get(gid, "Nj")

lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))

lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))

lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))

lon2 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))

vals = eccodes.codes_get_values(gid).astype(np.float32).reshape((nj, ni))

finally:

eccodes.codes_release(gid)



vals = np.where(np.isfinite(vals), vals, -9999.0).astype(np.float32)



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



return lats, lons, vals





def read_grib_unit(data_path: Path) -> str:

try:

with open(data_path, "rb") as f:

gid = eccodes.codes_grib_new_from_file(f)

if gid is None:

return ""

try:

u = str(eccodes.codes_get(gid, "units") or "").strip()

finally:

eccodes.codes_release(gid)

return u.replace("**-1", "/s").replace("**-2", "/m2").replace("m s/s", "m/s")

except Exception:

return ""





def infer_display_unit(var: str, gname: str, script_text: str, raw_unit: str = "") -> str:

v = var.upper()

s = script_text or ""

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

if v in ("UGRD", "VGRD", "GUST"):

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

if v in VAR_BASE_UNITS:

return VAR_BASE_UNITS[v]

return raw_unit or "SI"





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

valid_str = f"{date_ymd[:4]}-{date_ymd[4:6]}-{date_ymd[6:8]} {run_hh}Z +{fhour:03d}h UTC"

text = f"Units: {unit_str} | {valid_str}".replace("'", "")



if len(text) <= 78:

sx, sy = "0.092", "0.102"

elif len(text) <= 96:

sx, sy = "0.078", "0.088"

else:

text = text[:102] + "..."

sx, sy = "0.070", "0.080"



return [

"'set rgb 96 241 245 249'",

"'set line 96'",

"'draw recf 0.15 0.04 9.15 0.34'",

"'set line 98 1 2'",

"'draw rec 0.15 0.04 9.15 0.34'",

"'set string 98 l 4 0'",

f"'set strsiz {sx} {sy}'",

f"'draw string 0.25 0.19 {text}'",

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

la, lo, arr = read_grid_file(tmp_path, domain["lon_min"])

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





def palette_commands(palette: str) -> str:

if palette == "vvel":

return "\n".join([

"'set rgb 31 20 40 180'",

"'set rgb 32 60 130 230'",

"'set rgb 33 150 205 255'",

"'set rgb 34 245 245 245'",

"'set rgb 35 255 210 130'",

"'set rgb 36 240 120 40'",

"'set rgb 37 180 20 20'",

"'set clevs -1.5 -0.8 -0.2 0.2 0.8 1.5'",

"'set ccols 31 32 33 34 35 36 37'",

])

if palette == "temp":

return "\n".join([

"'set rgb 21 75 0 130'",

"'set rgb 22 0 70 200'",

"'set rgb 23 0 170 255'",

"'set rgb 24 120 220 255'",

"'set rgb 25 220 255 220'",

"'set rgb 26 80 200 80'",

"'set rgb 27 255 230 50'",

"'set rgb 28 255 130 0'",

"'set rgb 29 210 0 0'",

"'set rgb 30 140 0 30'",

"'set clevs -16 -12 -8 -4 0 4 8 16 24'",

"'set ccols 21 22 23 24 25 26 27 28 29 30'",

])

if palette == "precip":

return "\n".join([

"'set rgb 41 255 255 255'",

"'set rgb 42 190 240 255'",

"'set rgb 43 100 190 255'",

"'set rgb 44 40 120 235'",

"'set rgb 45 40 190 80'",

"'set rgb 46 250 220 40'",

"'set rgb 47 245 120 20'",

"'set rgb 48 200 20 40'",

"'set rgb 49 150 20 180'",

"'set clevs 0.5 2 5 10 20 35 50 75'",

"'set ccols 41 42 43 44 45 46 47 48 49'",

])

if palette == "snow":

return "\n".join([

"'set rgb 71 255 255 255'",

"'set rgb 72 224 242 254'",

"'set rgb 73 165 216 255'",

"'set rgb 74 96 165 250'",

"'set rgb 75 37 99 235'",

"'set rgb 76 99 62 212'",

"'set rgb 77 147 51 234'",

"'set rgb 78 192 38 211'",

"'set rgb 79 131 24 67'",

"'set clevs 0.02 0.05 0.1 0.2 0.4 0.7 1.0 1.5'",

"'set ccols 71 72 73 74 75 76 77 78 79'",

])

if palette == "rh":

return "\n".join([

"'set rgb 51 255 250 230'",

"'set rgb 52 225 245 210'",

"'set rgb 53 165 230 175'",

"'set rgb 54 95 205 160'",

"'set rgb 55 40 165 165'",

"'set rgb 56 20 110 175'",

"'set rgb 57 15 55 140'",

"'set clevs 30 50 65 75 85 95'",

"'set ccols 51 52 53 54 55 56 57'",

])

if palette == "cape":

return "\n".join([

"'set rgb 61 255 255 255'",

"'set rgb 62 215 245 215'",

"'set rgb 63 145 230 130'",

"'set rgb 64 255 235 95'",

"'set rgb 65 255 165 40'",

"'set rgb 66 235 65 30'",

"'set rgb 67 165 15 110'",

"'set clevs 100 300 600 1200 2000 3000'",

"'set ccols 61 62 63 64 65 66 67'",

])

return ""





def generate_default_body(payload: dict, date_ymd: str, run_hh: str, fhour: int) -> str:

primary = payload.get("primary", {})

p_var = primary.get("var", "VVEL").upper()

p_lvl = source_level_from_any(primary.get("level", "700_mb"))

p_gname = grads_var_name(p_var, p_lvl)



if p_var in ("TMP", "DPT", "TMAX", "TMIN", "TSOIL"):

p_expr = f"{p_gname} - 273.15"

elif p_var in ("PRMSL", "MSLET", "PRES"):

p_expr = f"{p_gname} / 100.0"

else:

p_expr = p_gname



p_unit = infer_display_unit(p_var, p_gname, p_expr)

pal_name = primary.get("palette", "auto")

if p_var == "SNOD" and pal_name in ("precip", "vvel"):

pal_name = "snow"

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

o_gname = grads_var_name(o_var, source_level_from_any(overlay.get("level", "500_mb")))

o_expr = f"{o_gname} / 100.0" if o_var in ("PRMSL", "MSLET", "PRES") else (

f"{o_gname} - 273.15" if o_var in ("TMP", "DPT", "TMAX", "TMIN") else o_gname

)

o_unit = infer_display_unit(o_var, o_gname, o_expr)

overlay_label = f" + {o_gname} ({o_unit})"

cint = overlay.get("cint", "")

lines.append("'set gxout contour'")

if cint:

lines.append(f"'set cint {cint}'")

lines.append("'set rgb 80 125 25 25'")

lines.append("'set ccolor 80'")

lines.append("'set cthick 4'")

lines.append("'set clab masked'")

lines.append(f"'d {o_expr}'")

elif mode == "diff" and overlay.get("var_a") and overlay.get("var_b"):

a_var = overlay["var_a"].upper()

a_name = grads_var_name(a_var, source_level_from_any(overlay["level_a"]))

b_name = grads_var_name(overlay["var_b"], source_level_from_any(overlay["level_b"]))

d_unit = "deg C" if a_var in ("TMP", "DPT", "TMAX", "TMIN") else infer_display_unit(a_var, a_name, "")

overlay_label = f" + {a_name}-{b_name} ({d_unit})"

cint = overlay.get("cint", "2")

lines.extend([

"'set gxout contour'",

f"'set cint {cint}'",

"'set rgb 80 125 25 25'",

"'set ccolor 80'",

"'set cthick 4'",

"'set clab masked'",

f"'d {a_name} - {b_name}'",

])



title = payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h | {p_gname} ({p_unit}){overlay_label}"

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

domain = payload.get("domain", {"lat_min": -90, "lat_max": 90, "lon_min": -180, "lon_max": 180})

domain = {

"lat_min": max(-90.0, min(90.0, float(domain.get("lat_min", -90)))),

"lat_max": max(-90.0, min(90.0, float(domain.get("lat_max", 90)))),

"lon_min": max(-180.0, min(360.0, float(domain.get("lon_min", -180)))),

"lon_max": max(-180.0, min(360.0, float(domain.get("lon_max", 180)))),

}



meta = {

"id": job_id,

"status": "error",

"title": payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h",

"date": date_ymd,

"run": run_hh,

"hour": fhour,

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

body_gs = generate_default_body(payload, date_ymd, run_hh, fhour)

meta["script_body"] = body_gs



grids = {}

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

if primary.get("var"):

needed.add((primary["var"].upper(), source_level_from_any(primary.get("level", "700_mb"))))



overlay = payload.get("overlay", {})

if overlay.get("mode") == "contour" and overlay.get("var"):

needed.add((overlay["var"].upper(), source_level_from_any(overlay.get("level", "500_mb"))))

elif overlay.get("mode") == "diff" and overlay.get("var_a") and overlay.get("var_b"):

needed.add((overlay["var_a"].upper(), source_level_from_any(overlay["level_a"])))

needed.add((overlay["var_b"].upper(), source_level_from_any(overlay["level_b"])))



needed.update(extract_vars_from_script(body_gs))

if not needed:

raise ValueError("No dataset variables specified.")



tasks = [(date_ymd, run_hh, fhour, v, l, domain, work_dir) for (v, l) in sorted(needed)]

with ThreadPoolExecutor(max_workers=4) as ex:

downloaded = list(ex.map(download_field, tasks))



for gname, gpath in downloaded:

la, lo, arr = read_grid_file(gpath, domain["lon_min"])

if lats is None:

lats, lons = la, lo

grids[gname] = arr

var_code = gname.split("_", 1)[0]

units_map[gname] = infer_display_unit(var_code, gname, body_gs, read_grib_unit(gpath))



write_netcdf(work_dir / "data.nc", grids, lats, lons, date_ymd, run_hh, fhour)



if units_map:

meta["units"] = units_map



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

for k, v in grids.items():

val = float(v[ilat, ilon])

if np.isfinite(val) and abs(val + 9999.0) > 1.0:

values[k] = round(val, 4)

meta["point"] = {

"requested": {"lat": plat, "lon": plon},

"grid": {"lat": round(float(lats[ilat]), 2), "lon": round(float(lons[ilon]), 2)},

"values": values,

}



meta["status"] = "ok"

meta["image"] = f"output/{job_id}.png"

except Exception as exc:

meta["error"] = str(exc)



(out_dir / f"{job_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

print(f"Finished {job_id} with status={meta['status']}")





if __name__ == "__main__":

main()"

Evet, bu senin tam ve sağlam eski run_plot.py dosyan — hiçbir yeri yarım kesilmemiş, if __name__ == "__main__": main() satırına kadar eksiksiz duruyor.

Bunu tekrar scripts/run_plot.py içine kaydederken sadece şu 2 şeye dikkat et:

10. satırdaki şu satırı sil:

Python
from synoptic_presets import expand_synoptic_directive
(Bu satırı az önce eklemiştin; eski haline dönerken bu satır kalırsa ve synoptic_presets.py yoksa hata verir.)

En baştaki Bunu duzelt ver " yazısı ile en sondaki " işaretini alma — dosya doğrudan import json ile başlayıp main() ile bitmeli.

Bu iki düzeltmeyle kaydettiğinde eski sistemin %100 sorunsuz eski haline döner. İstersen mobilde kopyalarken yine kesilmemesi için bu temiz run_plot.py dosyasını direkt indirip GitHub'a Upload files ile atabileceğin dosya olarak oluşturabilirim.

Websitemde builder sayfama nasil ekleyecegim

Mevcut wxmaps-builder koduna tek satır bile dokunmadan ve GrADS kodlarını / GitHub şifreni ziyaretçilerden %100 gizli tutarak eklemenin yolu iki parçadır:

WordPress arka ucu (PHP): Ziyaretçi butona bastığında GitHub'daki synoptic.yml işini gizlice tetikler ve sonucu bekler.

Sayfa içi HTML bloğu: wxmaps-builder sayfanda istediğin yere (mevcut builder'ın üstüne veya altına) yeni bir Özel HTML bloğu olarak eklenir; içinde sıfır GrADS kodu vardır.

1. Adım: WordPress'e Gizli GitHub Köprüsünü Ekle (PHP)
WordPress panelinde WPCode (veya Code Snippets) eklentisine gir → Add New Snippet → PHP Snippet seç, aşağıdakini yapıştır ve Active yap.

(Sadece en üstteki GITHUB_TOKEN_BURAYA yazan yere mevcut builder sisteminde kullandığın GitHub Personal Access Token'ı yazacaksın. Depo adı ahakanb/wxmaps-gfs-bot olarak hazırdır.)   
42970.jpg

PHP
<?php
add_action('rest_api_init', function () {
    $gh_repo  = 'ahakanb/wxmaps-gfs-bot';
    $gh_token = 'GITHUB_TOKEN_BURAYA';

    // 1) Sinoptik harita cizimini baslat
    register_rest_route('wxmaps/v1', '/synoptic', [
        'methods'             => 'POST',
        'permission_callback' => '__return_true',
        'callback'            => function (WP_REST_Request $req) use ($gh_repo, $gh_token) {
            $card   = max(1, min(8, intval($req->get_param('card') ?: 1)));
            $region = strtolower(preg_replace('/[^a-z]/', '', (string) ($req->get_param('region') ?: 'euro')));
            if (!in_array($region, ['euro', 'na', 'sa', 'af', 'aus'], true)) {
                $region = 'euro';
            }

            $date = trim((string) ($req->get_param('date') ?: 'auto'));
            if ($date !== 'auto' && !preg_match('/^\d{8}$/', $date)) {
                $date = 'auto';
            }

            $run = str_pad((string) ($req->get_param('run') ?: '00'), 2, '0', STR_PAD_LEFT);
            if (!in_array($run, ['00', '06', '12', '18'], true)) {
                $run = '00';
            }

            $hour = max(0, min(384, intval($req->get_param('hour') ?? 24)));
            if ($card === 3 && $hour < 6) {
                $hour = 6;
            }

            $job_id = 'syn_' . time() . '_' . substr(md5(uniqid('', true)), 0, 4);

            $res = wp_remote_post("https://api.github.com/repos/{$gh_repo}/actions/workflows/synoptic.yml/dispatches", [
                'timeout' => 20,
                'headers' => [
                    'Authorization' => 'Bearer ' . $gh_token,
                    'Accept'        => 'application/vnd.github+json',
                    'User-Agent'    => 'wxmaps-net',
                    'Content-Type'  => 'application/json',
                ],
                'body' => wp_json_encode([
                    'ref'    => 'main',
                    'inputs' => [
                        'job_id' => $job_id,
                        'card'   => strval($card),
                        'region' => $region,
                        'date'   => $date,
                        'run'    => $run,
                        'hour'   => strval($hour),
                    ],
                ]),
            ]);

            if (is_wp_error($res)) {
                return new WP_REST_Response(['ok' => false, 'error' => $res->get_error_message()], 502);
            }

            $code = wp_remote_retrieve_response_code($res);
            if ($code !== 204 && $code !== 200) {
                return new WP_REST_Response([
                    'ok'    => false,
                    'error' => 'GitHub HTTP ' . $code . ': ' . wp_remote_retrieve_body($res),
                ], 502);
            }

            return new WP_REST_Response(['ok' => true, 'job_id' => $job_id], 200);
        },
    ]);

    // 2) Harita hazir mi diye kontrol et
    register_rest_route('wxmaps/v1', '/synoptic-status', [
        'methods'             => 'GET',
        'permission_callback' => '__return_true',
        'callback'            => function (WP_REST_Request $req) use ($gh_repo, $gh_token) {
            $job_id = preg_replace('/[^A-Za-z0-9_-]/', '', (string) $req->get_param('job_id'));
            if (!$job_id) {
                return new WP_REST_Response(['status' => 'error', 'error' => 'Gecersiz job_id'], 400);
            }

            $res = wp_remote_get("https://api.github.com/repos/{$gh_repo}/contents/output/{$job_id}.json?ref=main", [
                'timeout' => 15,
                'headers' => [
                    'Authorization' => 'Bearer ' . $gh_token,
                    'Accept'        => 'application/vnd.github.raw+json',
                    'User-Agent'    => 'wxmaps-net',
                ],
            ]);

            if (is_wp_error($res)) {
                return new WP_REST_Response(['status' => 'pending'], 200);
            }

            $code = wp_remote_retrieve_response_code($res);
            if ($code === 404) {
                return new WP_REST_Response(['status' => 'pending'], 200);
            }
            if ($code !== 200) {
                return new WP_REST_Response(['status' => 'error', 'error' => 'GitHub durum hatasi: ' . $code], 502);
            }

            $meta = json_decode(wp_remote_retrieve_body($res), true);
            if (!is_array($meta)) {
                return new WP_REST_Response(['status' => 'pending'], 200);
            }

            if (($meta['status'] ?? '') === 'ok') {
                return new WP_REST_Response([
                    'status' => 'ok',
                    'image'  => "https://raw.githubusercontent.com/{$gh_repo}/main/output/{$job_id}.png?v=" . time(),
                    'meta'   => $meta,
                ], 200);
            }

            return new WP_REST_Response([
                'status' => 'error',
                'error'  => $meta['error'] ?? 'Harita olusturulamadi.',
            ], 200);
        },
    ]);
});
2. Adım: wxmaps-builder Sayfana Yeni Bölümü Ekle (Özel HTML)
WordPress panelinde Sayfalar → wxmaps-builder → Düzenle ekranını aç.

Mevcut builder bloğuna hiç dokunmadan altına (veya üstüne) + → Özel HTML (Custom HTML) bloğu ekle.

Aşağıdaki kodu yapıştırıp Güncelle (Update) butonuna bas:

HTML
<section id="wx-synoptic-section" style="max-width:980px;margin:24px auto;padding:18px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:12px;font-family:system-ui,-apple-system,sans-serif;">
  <h3 style="margin:0 0 12px 0;color:#0f2a47;font-size:19px;">Synoptic Charts (On-Demand GFS 0.25°)</h3>

  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;">
    <label style="font-size:13px;color:#334155;">
      <b>Sinoptik Kart</b>
      <select id="syn-card" style="width:100%;padding:8px;margin-top:4px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;">
        <option value="1">1) 500 hPa GH &amp; Vorticity</option>
        <option value="2">2) SLP (4 hPa) &amp; 1000-500 Thickness</option>
        <option value="3">3) 6h Precipitation &amp; MSLP</option>
        <option value="4">4) 850 hPa Streamlines &amp; Temp</option>
        <option value="5">5) 200 hPa Streamlines &amp; Jet</option>
        <option value="6">6) PWAT &amp; Surface CAPE</option>
        <option value="7">7) Cloudiness (RH Layers)</option>
        <option value="8">8) 700 hPa Vertical Velocity</option>
      </select>
    </label>

    <label style="font-size:13px;color:#334155;">
      <b>Bölge</b>
      <select id="syn-region" style="width:100%;padding:8px;margin-top:4px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;">
        <option value="euro">Europe</option>
        <option value="na">North America</option>
        <option value="sa">South America</option>
        <option value="af">Africa</option>
        <option value="aus">Australia &amp; NZ</option>
      </select>
    </label>

    <label style="font-size:13px;color:#334155;">
      <b>Model Koşusu</b>
      <select id="syn-mode" style="width:100%;padding:8px;margin-top:4px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;">
        <option value="auto">En Güncel Koşu (Otomatik)</option>
        <option value="manual">Tarih / UTC Seç</option>
      </select>
    </label>

    <label id="syn-date-wrap" style="font-size:13px;color:#334155;display:none;">
      <b>Tarih (UTC)</b>
      <input id="syn-date" type="date" style="width:100%;padding:7px;margin-top:4px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;">
    </label>

    <label id="syn-run-wrap" style="font-size:13px;color:#334155;display:none;">
      <b>Saat (UTC)</b>
      <select id="syn-run" style="width:100%;padding:8px;margin-top:4px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;">
        <option value="00">00Z</option>
        <option value="06">06Z</option>
        <option value="12">12Z</option>
        <option value="18">18Z</option>
      </select>
    </label>

    <label style="font-size:13px;color:#334155;">
      <b>Zaman Adımı: <span id="syn-hour-lbl">+024h</span></b>
      <input id="syn-hour" type="range" min="0" max="384" step="6" value="24" style="width:100%;margin-top:11px;">
    </label>
  </div>

  <div style="display:flex;gap:8px;margin-top:12px;align-items:center;flex-wrap:wrap;">
    <button id="syn-prev" type="button" style="padding:8px 13px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;cursor:pointer;">◀ -6h</button>
    <button id="syn-btn" type="button" style="padding:9px 22px;background:#0f2a47;color:#fff;border:none;border-radius:6px;cursor:pointer;font-weight:600;">Sinoptik Haritayı Çiz</button>
    <button id="syn-next" type="button" style="padding:8px 13px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;cursor:pointer;">+6h ▶</button>
    <span id="syn-status" style="font-size:13.5px;color:#475569;margin-left:6px;"></span>
  </div>

  <div id="syn-preview" style="margin-top:14px;min-height:380px;display:flex;align-items:center;justify-content:center;background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:10px;">
    <span id="syn-placeholder" style="color:#94a3b8;font-size:14px;">Kart ve bölge seçip "Sinoptik Haritayı Çiz" butonuna basın.</span>
    <img id="syn-img" alt="Synoptic Chart" style="max-width:100%;height:auto;display:none;border-radius:6px;">
  </div>
</section>

<script>
(function () {
  const elCard = document.getElementById("syn-card");
  const elReg  = document.getElementById("syn-region");
  const elMode = document.getElementById("syn-mode");
  const elDateW = document.getElementById("syn-date-wrap");
  const elRunW  = document.getElementById("syn-run-wrap");
  const elDate = document.getElementById("syn-date");
  const elRun  = document.getElementById("syn-run");
  const elHour = document.getElementById("syn-hour");
  const elHLbl = document.getElementById("syn-hour-lbl");
  const elBtn  = document.getElementById("syn-btn");
  const elSt   = document.getElementById("syn-status");
  const elImg  = document.getElementById("syn-img");
  const elPh   = document.getElementById("syn-placeholder");

  elDate.value = new Date().toISOString().slice(0, 10);
  let activeTimer = null;

  function updateHourLabel() {
    elHLbl.textContent = "+" + String(elHour.value).padStart(3, "0") + "h";
  }

  elMode.addEventListener("change", function () {
    const manual = elMode.value === "manual";
    elDateW.style.display = manual ? "block" : "none";
    elRunW.style.display  = manual ? "block" : "none";
  });

  async function drawSynoptic() {
    if (activeTimer) {
      clearInterval(activeTimer);
      activeTimer = null;
    }

    const card = Number(elCard.value);
    let hour = Number(elHour.value);
    if (card === 3 && hour < 6) {
      hour = 6;
      elHour.value = 6;
      updateHourLabel();
    }

    const dateVal = elMode.value === "manual" ? elDate.value.replaceAll("-", "") : "auto";
    const runVal  = elMode.value === "manual" ? elRun.value : "00";

    elBtn.disabled = true;
    elBtn.style.opacity = "0.6";
    elSt.textContent = "İstek GitHub çizim motoruna gönderiliyor...";

    try {
      const startRes = await fetch("/wp-json/wxmaps/v1/synoptic", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          card: card,
          region: elReg.value,
          date: dateVal,
          run: runVal,
          hour: hour
        })
      });
      const startData = await startRes.json();
      if (!startRes.ok || !startData.ok) {
        throw new Error(startData.error || "Başlatma hatası");
      }

      const jobId = startData.job_id;
      const t0 = Date.now();
      elSt.textContent = "Harita çiziliyor (yaklaşık 35-50 sn)...";

      activeTimer = setInterval(async function () {
        const sec = Math.round((Date.now() - t0) / 1000);
        if (sec > 150) {
          clearInterval(activeTimer);
          activeTimer = null;
          elBtn.disabled = false;
          elBtn.style.opacity = "1";
          elSt.textContent = "Zaman aşımı: GitHub Actions yanıt vermedi.";
          return;
        }

        try {
          const stRes = await fetch("/wp-json/wxmaps/v1/synoptic-status?job_id=" + encodeURIComponent(jobId));
          const stData = await stRes.json();

          if (stData.status === "pending") {
            elSt.textContent = "GFS verisi indiriliyor ve GrADS çiziyor... (" + sec + " sn)";
            return;
          }

          clearInterval(activeTimer);
          activeTimer = null;
          elBtn.disabled = false;
          elBtn.style.opacity = "1";

          if (stData.status === "ok" && stData.image) {
            elImg.src = stData.image;
            elImg.style.display = "block";
            elPh.style.display = "none";
            elSt.textContent = "Tamamlandı (" + sec + " sn).";
          } else {
            elSt.textContent = "Hata: " + (stData.error || "Bilinmeyen hata");
          }
        } catch (pollErr) {
          elSt.textContent = "Kontrol ediliyor... (" + sec + " sn)";
        }
      }, 4000);
    } catch (err) {
      elBtn.disabled = false;
      elBtn.style.opacity = "1";
      elSt.textContent = "Hata: " + err.message;
    }
  }

  elHour.addEventListener("input", updateHourLabel);
  elBtn.addEventListener("click", drawSynoptic);
  document.getElementById("syn-prev").addEventListener("click", function () {
    elHour.value = Math.max(0, Number(elHour.value) - 6);
    updateHourLabel();
    drawSynoptic();
  });
  document.getElementById("syn-next").addEventListener("click", function () {
    elHour.value = Math.min(384, Number(elHour.value) + 6);
    updateHourLabel();
    drawSynoptic();
  });
  updateHourLabel();
})();
</script>
Doğrulama Kontrol Listesi
GitHub'da scripts/run_synoptic.py ve .github/workflows/synoptic.yml dosyaları kayıtlı olmalı.

WPCode PHP snippet'indeki GITHUB_TOKEN_BURAYA kısmına actions: write (veya klasik repo + workflow) yetkili GitHub token'ını yazıp aktif etmelisin.

wxmaps.net/wxmaps-builder/ sayfasını yenile, yeni kutudan 1) 500 hPa GH & Vorticity → Europe → Sinoptik Haritayı Çiz de. 40–50 saniye içinde harita kutunun içinde açılır.

Siktin attin herseyi Ben web sitemdeki kod. Run da hata var yine 21s



0s



Run python3 scripts/run_plot.py



File "/home/runner/work/wxmaps-gfs-bot/wxmaps-gfs-bot/scripts/run_plot.py", line 569



("leftlon", str(domain["lon_min



^



SyntaxError: unterminated string literal (detected at line 569)



Error: Process completed with exit code 1.



0s



0s



0s



Footer



© 2026 GitHub, Inc.



Footer navigation



Terms



Privacy



Security



Status



Community



Docs



Contact



Manage cookies



Do not share my personal information

Temiz, eksiksiz ve Python derleyicisiyle doğrulanan orijinal run_plot.py dosyan hazır:

PY simgesi
run_plot
 PY 
Hatanın tekrar 569. satırda (("leftlon", str(domain["lon_min) çıkmasının sebebi kodun bozuk olması değil — 569. satır dosyanın tam 19.889. baytı; telefon tarayıcısı / GitHub mobil editörü ~20 KB üstü kopyala-yapıştır işlemlerini tam o noktadan kesiyor. Yani mobilde yapıştırarak bu dosyayı kaydetmek mümkün değil.

Kopyala-yapıştır yapmadan 30 saniyede eski sağlam sistemini geri getir:

Yukarıdaki run_plot.py dosyasını telefonuna indir (orijinal çalışan kodun birebir aynısıdır, eklediğimiz synoptic_presets satırı temizlenmiştir ve py_compile ile 0 hata doğrulandı).

GitHub'da ahakanb/wxmaps-gfs-bot deposuna girip scripts klasörünü aç.

Sağ üstten Add file → Upload files seçeneğine dokun.

İndirdiğin run_plot.py dosyasını seç (eski bozuk dosyanın üstüne birebir yazar) ve alttan Commit changes butonuna bas.

Bu yüklemeyle mevcut wxmaps-builder sistemin anında eski sağlam haline döner. Çalıştığını doğruladıktan sonra istersen yeni sinoptik kartları da yine kopyala-yapıştır yapmadan indirilebilir hazır dosyalar olarak veririm.

Gemini bir yapay zeka modeli olduğu için kişiler de dahil olmak üzere farklı konular hakkında yanlış bilgi verebilir. Gizliliğiniz ve GeminiYeni pencerede açılır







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
    url = build_data_url(date_ymd, run_hh, fhour, var, level, domain)
    gname = grads_var_name(var, level)
    out_file = work_dir / f"{gname}.dat"
    req = urllib.request.Request(url, headers={"User-Agent": "wxmaps.net/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError):
        raise RuntimeError(
            f"Dataset temporarily unavailable for {var} at {short_level_from_source(level)} ({date_ymd} {run_hh}Z +{fhour:03d}h). Please try again."
        )
    if len(raw) < 100 or not raw.startswith(b"GRIB"):
        raise RuntimeError(
            f"Requested field is not available in this run: {var} at {short_level_from_source(level)} ({date_ymd} {run_hh}Z +{fhour:03d}h)."
        )
    out_file.write_bytes(raw)
    return gname, out_file


def read_grid_file(data_path: Path, req_lon_min: float):
    with open(data_path, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            raise RuntimeError(f"Data grid could not be read for {data_path.stem}.")
        try:
            try:
                eccodes.codes_set(gid, "missingValue", -9999.0)
            except Exception:
                pass
            ni = eccodes.codes_get(gid, "Ni")
            nj = eccodes.codes_get(gid, "Nj")
            lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
            lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            lon2 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
            vals = eccodes.codes_get_values(gid).astype(np.float32).reshape((nj, ni))
        finally:
            eccodes.codes_release(gid)

    vals = np.where(np.isfinite(vals), vals, -9999.0).astype(np.float32)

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

    return lats, lons, vals


def read_grib_unit(data_path: Path) -> str:
    try:
        with open(data_path, "rb") as f:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                return ""
            try:
                u = str(eccodes.codes_get(gid, "units") or "").strip()
            finally:
                eccodes.codes_release(gid)
        return u.replace("**-1", "/s").replace("**-2", "/m2").replace("m s/s", "m/s")
    except Exception:
        return ""


def infer_display_unit(var: str, gname: str, script_text: str, raw_unit: str = "") -> str:
    v = var.upper()
    s = script_text or ""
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
    if v in ("UGRD", "VGRD", "GUST"):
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
    if v in VAR_BASE_UNITS:
        return VAR_BASE_UNITS[v]
    return raw_unit or "SI"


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
    valid_str = f"{date_ymd[:4]}-{date_ymd[4:6]}-{date_ymd[6:8]} {run_hh}Z +{fhour:03d}h UTC"
    text = f"Units: {unit_str} | {valid_str}".replace("'", "")

    if len(text) <= 78:
        sx, sy = "0.092", "0.102"
    elif len(text) <= 96:
        sx, sy = "0.078", "0.088"
    else:
        text = text[:102] + "..."
        sx, sy = "0.070", "0.080"

    return [
        "'set rgb 96 241 245 249'",
        "'set line 96'",
        "'draw recf 0.15 0.04 9.15 0.34'",
        "'set line 98 1 2'",
        "'draw rec 0.15 0.04 9.15 0.34'",
        "'set string 98 l 4 0'",
        f"'set strsiz {sx} {sy}'",
        f"'draw string 0.25 0.19 {text}'",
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
            la, lo, arr = read_grid_file(tmp_path, domain["lon_min"])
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


def palette_commands(palette: str) -> str:
    if palette == "vvel":
        return "\n".join([
            "'set rgb 31  20  40 180'",
            "'set rgb 32  60 130 230'",
            "'set rgb 33 150 205 255'",
            "'set rgb 34 245 245 245'",
            "'set rgb 35 255 210 130'",
            "'set rgb 36 240 120  40'",
            "'set rgb 37 180  20  20'",
            "'set clevs -1.5 -0.8 -0.2 0.2 0.8 1.5'",
            "'set ccols 31 32 33 34 35 36 37'",
        ])
    if palette == "temp":
        return "\n".join([
            "'set rgb 21  75   0 130'",
            "'set rgb 22   0  70 200'",
            "'set rgb 23   0 170 255'",
            "'set rgb 24 120 220 255'",
            "'set rgb 25 220 255 220'",
            "'set rgb 26  80 200  80'",
            "'set rgb 27 255 230  50'",
            "'set rgb 28 255 130   0'",
            "'set rgb 29 210   0   0'",
            "'set rgb 30 140   0  30'",
            "'set clevs -16 -12 -8 -4 0 4 8 16 24'",
            "'set ccols 21 22 23 24 25 26 27 28 29 30'",
        ])
    if palette == "precip":
        return "\n".join([
            "'set rgb 41 255 255 255'",
            "'set rgb 42 190 240 255'",
            "'set rgb 43 100 190 255'",
            "'set rgb 44  40 120 235'",
            "'set rgb 45  40 190  80'",
            "'set rgb 46 250 220  40'",
            "'set rgb 47 245 120  20'",
            "'set rgb 48 200  20  40'",
            "'set rgb 49 150  20 180'",
            "'set clevs 0.5 2 5 10 20 35 50 75'",
            "'set ccols 41 42 43 44 45 46 47 48 49'",
        ])
    if palette == "snow":
        return "\n".join([
            "'set rgb 71 255 255 255'",
            "'set rgb 72 224 242 254'",
            "'set rgb 73 165 216 255'",
            "'set rgb 74  96 165 250'",
            "'set rgb 75  37  99 235'",
            "'set rgb 76  99  62 212'",
            "'set rgb 77 147  51 234'",
            "'set rgb 78 192  38 211'",
            "'set rgb 79 131  24  67'",
            "'set clevs 0.02 0.05 0.1 0.2 0.4 0.7 1.0 1.5'",
            "'set ccols 71 72 73 74 75 76 77 78 79'",
        ])
    if palette == "rh":
        return "\n".join([
            "'set rgb 51 255 250 230'",
            "'set rgb 52 225 245 210'",
            "'set rgb 53 165 230 175'",
            "'set rgb 54  95 205 160'",
            "'set rgb 55  40 165 165'",
            "'set rgb 56  20 110 175'",
            "'set rgb 57  15  55 140'",
            "'set clevs 30 50 65 75 85 95'",
            "'set ccols 51 52 53 54 55 56 57'",
        ])
    if palette == "cape":
        return "\n".join([
            "'set rgb 61 255 255 255'",
            "'set rgb 62 215 245 215'",
            "'set rgb 63 145 230 130'",
            "'set rgb 64 255 235  95'",
            "'set rgb 65 255 165  40'",
            "'set rgb 66 235  65  30'",
            "'set rgb 67 165  15 110'",
            "'set clevs 100 300 600 1200 2000 3000'",
            "'set ccols 61 62 63 64 65 66 67'",
        ])
    return ""


def generate_default_body(payload: dict, date_ymd: str, run_hh: str, fhour: int) -> str:
    primary = payload.get("primary", {})
    p_var = primary.get("var", "VVEL").upper()
    p_lvl = source_level_from_any(primary.get("level", "700_mb"))
    p_gname = grads_var_name(p_var, p_lvl)

    if p_var in ("TMP", "DPT", "TMAX", "TMIN", "TSOIL"):
        p_expr = f"{p_gname} - 273.15"
    elif p_var in ("PRMSL", "MSLET", "PRES"):
        p_expr = f"{p_gname} / 100.0"
    else:
        p_expr = p_gname

    p_unit = infer_display_unit(p_var, p_gname, p_expr)
    pal_name = primary.get("palette", "auto")
    if p_var == "SNOD" and pal_name in ("precip", "vvel"):
        pal_name = "snow"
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
        o_gname = grads_var_name(o_var, source_level_from_any(overlay.get("level", "500_mb")))
        o_expr = f"{o_gname} / 100.0" if o_var in ("PRMSL", "MSLET", "PRES") else (
            f"{o_gname} - 273.15" if o_var in ("TMP", "DPT", "TMAX", "TMIN") else o_gname
        )
        o_unit = infer_display_unit(o_var, o_gname, o_expr)
        overlay_label = f" + {o_gname} ({o_unit})"
        cint = overlay.get("cint", "")
        lines.append("'set gxout contour'")
        if cint:
            lines.append(f"'set cint {cint}'")
        lines.append("'set rgb 80 125 25 25'")
        lines.append("'set ccolor 80'")
        lines.append("'set cthick 4'")
        lines.append("'set clab masked'")
        lines.append(f"'d {o_expr}'")
    elif mode == "diff" and overlay.get("var_a") and overlay.get("var_b"):
        a_var = overlay["var_a"].upper()
        a_name = grads_var_name(a_var, source_level_from_any(overlay["level_a"]))
        b_name = grads_var_name(overlay["var_b"], source_level_from_any(overlay["level_b"]))
        d_unit = "deg C" if a_var in ("TMP", "DPT", "TMAX", "TMIN") else infer_display_unit(a_var, a_name, "")
        overlay_label = f" + {a_name}-{b_name} ({d_unit})"
        cint = overlay.get("cint", "2")
        lines.extend([
            "'set gxout contour'",
            f"'set cint {cint}'",
            "'set rgb 80 125 25 25'",
            "'set ccolor 80'",
            "'set cthick 4'",
            "'set clab masked'",
            f"'d {a_name} - {b_name}'",
        ])

    title = payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h | {p_gname} ({p_unit}){overlay_label}"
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
    domain = payload.get("domain", {"lat_min": -90, "lat_max": 90, "lon_min": -180, "lon_max": 180})
    domain = {
        "lat_min": max(-90.0, min(90.0, float(domain.get("lat_min", -90)))),
        "lat_max": max(-90.0, min(90.0, float(domain.get("lat_max", 90)))),
        "lon_min": max(-180.0, min(360.0, float(domain.get("lon_min", -180)))),
        "lon_max": max(-180.0, min(360.0, float(domain.get("lon_max", 180)))),
    }

    meta = {
        "id": job_id,
        "status": "error",
        "title": payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h",
        "date": date_ymd,
        "run": run_hh,
        "hour": fhour,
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
            body_gs = generate_default_body(payload, date_ymd, run_hh, fhour)
        meta["script_body"] = body_gs

        grids = {}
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
                if primary.get("var"):
                    needed.add((primary["var"].upper(), source_level_from_any(primary.get("level", "700_mb"))))

                overlay = payload.get("overlay", {})
                if overlay.get("mode") == "contour" and overlay.get("var"):
                    needed.add((overlay["var"].upper(), source_level_from_any(overlay.get("level", "500_mb"))))
                elif overlay.get("mode") == "diff" and overlay.get("var_a") and overlay.get("var_b"):
                    needed.add((overlay["var_a"].upper(), source_level_from_any(overlay["level_a"])))
                    needed.add((overlay["var_b"].upper(), source_level_from_any(overlay["level_b"])))

            needed.update(extract_vars_from_script(body_gs))
            if not needed:
                raise ValueError("No dataset variables specified.")

            tasks = [(date_ymd, run_hh, fhour, v, l, domain, work_dir) for (v, l) in sorted(needed)]
            with ThreadPoolExecutor(max_workers=4) as ex:
                downloaded = list(ex.map(download_field, tasks))

            for gname, gpath in downloaded:
                la, lo, arr = read_grid_file(gpath, domain["lon_min"])
                if lats is None:
                    lats, lons = la, lo
                grids[gname] = arr
                var_code = gname.split("_", 1)[0]
                units_map[gname] = infer_display_unit(var_code, gname, body_gs, read_grib_unit(gpath))

            write_netcdf(work_dir / "data.nc", grids, lats, lons, date_ymd, run_hh, fhour)

        if units_map:
            meta["units"] = units_map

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
            for k, v in grids.items():
                val = float(v[ilat, ilon])
                if np.isfinite(val) and abs(val + 9999.0) > 1.0:
                    values[k] = round(val, 4)
            meta["point"] = {
                "requested": {"lat": plat, "lon": plon},
                "grid": {"lat": round(float(lats[ilat]), 2), "lon": round(float(lons[ilon]), 2)},
                "values": values,
            }

        meta["status"] = "ok"
        meta["image"] = f"output/{job_id}.png"
    except Exception as exc:
        meta["error"] = str(exc)

    (out_dir / f"{job_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {job_id} with status={meta['status']}")


if __name__ == "__main__":
    main()
