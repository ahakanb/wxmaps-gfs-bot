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
            "'q shades'", "shd = result", "ln1 = sublin(shd, 1)", "cn = subwrd(ln1, 5)",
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
