import json
from pathlib import Path

OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)

entries = []
for jf in OUT_DIR.glob("*.json"):
    if jf.name == "gallery.json":
        continue
    try:
        data = json.loads(jf.read_text(encoding="utf-8"))
    except Exception:
        continue

    job_id = data.get("id")
    if data.get("status") != "ok" or not data.get("public", True):
        continue
    if not job_id or not (OUT_DIR / f"{job_id}.png").exists():
        continue

    entry_type = data.get("type")
    if not entry_type:
        if str(job_id).startswith("syn_"):
            entry_type = "synoptic"
        elif str(job_id).startswith("skw_"):
            entry_type = "skewt"
        else:
            entry_type = "standard"

    entries.append({
        "id": job_id,
        "type": entry_type,
        "card": data.get("card"),
        "region": data.get("region", ""),
        "location": data.get("location", ""),
        "lat": data.get("lat"),
        "lon": data.get("lon"),
        "title": data.get("title", job_id),
        "date": data.get("date", ""),
        "run": data.get("run", ""),
        "hour": data.get("hour", 0),
        "image": f"output/{job_id}.png",
        "json": f"output/{job_id}.json",
        "custom_script": bool(data.get("custom_script", False)),
        "created_at": data.get("created_at", ""),
    })

entries.sort(key=lambda x: x["created_at"], reverse=True)
(OUT_DIR / "gallery.json").write_text(
    json.dumps(entries[:100], indent=2),
    encoding="utf-8",
)
print(f"Gallery updated with {len(entries[:100])} plots.")
