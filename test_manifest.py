import json
import os
import sys
import datetime as dt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.manifest_json import build_manifest

NOW = dt.datetime(2026, 11, 29, 19, 30, 5, tzinfo=dt.timezone.utc)


def _put(root, path, data):
    p = root / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data), encoding="utf-8")


def test_products_present_only(tmp_path):
    _put(tmp_path, "embed/data/frames.json", {"generated_utc": "2026-11-29T19:28:00Z",
                                              "observation_utc": "2026-11-29T19:20:00Z"})
    _put(tmp_path, "obs/synop_latest.json", {"generated_at": "2026-11-29T19:27:00Z",
                                             "fetched_at": "2026-11-29T18:10:00Z"})
    _put(tmp_path, "static/points.json", [{"id": "LBSF"}])
    m = build_manifest(tmp_path, NOW)
    by = {p["id"]: p for p in m["products"]}
    assert set(by) == {"frames", "synop", "points"}
    assert m["generated_at"] == "2026-11-29T19:30:05Z" and m["cadence_min"] == 20
    assert by["frames"]["data_time"] == "2026-11-29T19:20:00Z"
    assert by["synop"]["generated_at"] == "2026-11-29T19:27:00Z"
    assert by["synop"]["data_time"] == "2026-11-29T18:10:00Z"      # cache: real age from fetched_at
    assert by["points"]["static"] is True and "cadence_min" not in by["points"]


def test_airports_created_with_offset(tmp_path):
    _put(tmp_path, "embed/data/airports.json", {"created": "2026-11-29T21:28:00+02:00",
                                                "radar_time": "2026-11-29T19:20:00Z"})
    p = build_manifest(tmp_path, NOW)["products"][0]
    assert p["generated_at"] == "2026-11-29T19:28:00Z" and p["data_time"] == "2026-11-29T19:20:00Z"
