"""manifest.json for the portal (docs/manifest.md in ilianrvd/ilianrvd.github.io).

Written at the end of every run (workflow step after run_nowcast.py) into the same Pages deploy.
A product is listed only when its file exists in docs/ in this run. Each product carries:
  generated_at - when this run wrote the file;
  data_time    - how old the data inside really is: observation time of the composite (frames.json),
                 radar time (airports.json), last successful download (METAR/SYNOP fetched_at; their
                 generated_at is the run time even when the reports come from the cache).
Usage: python tools/manifest_json.py [site_dir]   (default docs)
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = "https://github.com/ilianrvd/nowcasting-public"
DOC = REPO + "/blob/main/docs/formats/{}"
CADENCE_MIN = 20          # cron-job.org: every 20 min by day, ~30 min at night (measured 22-29.11.2026)
Z = "%Y-%m-%dT%H:%M:%SZ"

# id, path in docs/, field for generated_at, field for data_time, doc, cadence_min
PRODUCTS = [
    ("frames", "embed/data/frames.json", "generated_utc", "observation_utc", None, CADENCE_MIN),
    ("airports", "embed/data/airports.json", "created", "radar_time", None, CADENCE_MIN),
    ("metar", "obs/metar_latest.json", "generated_at", "fetched_at", "obs_metar.md", CADENCE_MIN),
    ("synop", "obs/synop_latest.json", "generated_at", "fetched_at", "obs_synop.md", 50),
    ("points", "static/points.json", None, None, "points.md", None),
]


def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def iso_z(ts):
    if not ts:
        return None
    t = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.astimezone(timezone.utc).strftime(Z)


def build_manifest(site_dir, now=None):
    site = Path(site_dir)
    now = now or datetime.now(timezone.utc)
    products = []
    for pid, path, gen_key, data_key, doc, cadence in PRODUCTS:
        d = _load(site / path)
        if d is None:
            continue
        p = {"id": pid, "path": path, "format": "json"}
        if doc:
            p["doc"] = DOC.format(doc)
        if cadence:
            p["cadence_min"] = cadence
        if isinstance(d, dict):
            if gen_key and d.get(gen_key):
                p["generated_at"] = iso_z(d[gen_key])
            if data_key and d.get(data_key):
                p["data_time"] = iso_z(d[data_key])
        if cadence is None:
            p["static"] = True       # changes only with a commit; no freshness check
        products.append(p)
    return {"schema": "portal.manifest/1.0", "generated_at": now.strftime(Z), "source": "nowcasting-public",
            "id": "nowcasting-public",
            "name": {"bg": "nowcasting-public", "en": "nowcasting-public"},
            "description": {"bg": "Радар, мълнии, конвекция, 0–6 ч", "en": "Radar, lightning, convection, 0–6 h"},
            "url": "https://ilianrvd.github.io/nowcasting-public/", "repo": REPO,
            "status": "experimental", "cadence_min": CADENCE_MIN,
            "embed": {"url": "embed/", "gated": True},
            "products": products}


def main():
    site = Path(sys.argv[1] if len(sys.argv) > 1 else "docs")
    m = build_manifest(site)
    (site / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"manifest.json: {len(m['products'])} products ({', '.join(p['id'] for p in m['products'])})")


if __name__ == "__main__":
    main()
