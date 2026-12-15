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
from netCDF4 import Dataset

DATA_SOURCE_BASE = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"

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

CBARN_GS = """function main(args)
'q shades'
shdinfo = result
if (subwrd(shdinfo,1)='None') ; return ; endif
'q gxinfo'
rec3 = sublin(result,3)
rec4 = sublin(result,4)
xmin = subwrd(rec3,4)
xmax = subwrd(rec3,6)
ymin = subwrd(rec4,4)

line1 = sublin(shdinfo,1)
cnum = subwrd(line1,5)
if (cnum < 2) ; return ; endif
xwid = (xmax - xmin) / cnum
ybot = ymin - 0.58
if (ybot < 0.22) ; ybot = 0.22 ; endif
ytop = ybot + 0.22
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
    if len(script) > 12000:
        raise ValueError("Custom script is too long (max 12000 chars).")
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
    opts = dict(re.findall(r"(\w+)=([^\s]+)", m.group(1)))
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
            ni = eccodes.codes_get(gid, "Ni")
            nj = eccodes.codes_get(gid, "Nj")
            lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
            lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            lon2 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
            vals = eccodes.codes_get_values(gid).astype(np.float32).reshape((nj, ni))
        finally:
            eccodes.codes_release(gid)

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
    if len(tasks) > 180:
        raise ValueError(f"Too many comparison steps ({len(tasks)} files; max 180). Increase step or reduce maxh.")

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
            "'set clevs -16 -12 -8 -4 0 4 8 16 24'",
            "'set ccols 21 22 23 24 25 26 27 28 29'",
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

    pal = palette_commands(primary.get("palette", "auto"))

    lines = [
        "'set gxout shaded'",
        pal,
        f"'d {p_expr}'",
        "'run cbarn.gs'",
    ]

    overlay = payload.get("overlay", {})
    mode = overlay.get("mode", "none")
    if mode == "contour" and overlay.get("var"):
        o_var = overlay["var"].upper()
        o_gname = grads_var_name(o_var, source_level_from_any(overlay.get("level", "500_mb")))
        o_expr = f"{o_gname} / 100.0" if o_var in ("PRMSL", "MSLET", "PRES") else (
            f"{o_gname} - 273.15" if o_var in ("TMP", "DPT", "TMAX", "TMIN") else o_gname
        )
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
        a_name = grads_var_name(overlay["var_a"], source_level_from_any(overlay["level_a"]))
        b_name = grads_var_name(overlay["var_b"], source_level_from_any(overlay["level_b"]))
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

    title = payload.get("title") or f"wxmaps.net {date_ymd} {run_hh}Z +{fhour:03d}h | {p_gname}"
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
        lats = lons = None
        cmp_cfg = parse_compare_directive(body_gs) if custom_body else None
        cmp_header = ""

        if cmp_cfg:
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

            write_netcdf(work_dir / "data.nc", grids, lats, lons, date_ymd, run_hh, fhour)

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
        footer = "\n".join([
            "'set vpage off'",
            "'set font 0'",
            "'set rgb 97 255 255 255'",
            "'set rgb 98 15 42 71'",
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
            raise RuntimeError("Plot could not be generated. Please verify your script syntax.")

        shutil.copy2(png_src, out_dir / f"{job_id}.png")

        pt = payload.get("point")
        if pt and pt.get("lat") is not None and pt.get("lon") is not None and grids and lats is not None:
            plat, plon = float(pt["lat"]), float(pt["lon"])
            ilat = int(np.argmin(np.abs(lats - plat)))
            ilon = int(np.argmin(np.abs(lons - plon)))
            values = {k: round(float(v[ilat, ilon]), 4) for k, v in grids.items()}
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
