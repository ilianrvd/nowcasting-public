import datetime as dt
import src.ingest.metar as M


class _R:
    content = b"x"

    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def test_fetch_portal(monkeypatch):
    data = {"reports": [
        {"id": "LBSF", "time": "2026-12-06T14:30:00Z", "raw": "LBSF 061430Z 00000KT 9999 -RA BKN020 03/01 Q1021"},
        {"id": "LBSF", "time": "2026-12-06T14:00:00Z", "raw": "LBSF 061400Z 00000KT 9999 BKN020 03/01 Q1021"},
        {"id": "XXXX", "time": "2026-12-06T14:00:00Z", "raw": "XXXX 061400Z"}]}
    seen = {}

    def get(url, params=None, timeout=None, headers=None):
        seen["url"], seen["params"] = url, params
        return _R(data)
    monkeypatch.setattr(M.requests, "get", get)
    recs = M.fetch_portal(["LBSF", "LBGO"])
    assert seen["url"].endswith("/airport-nowcast/obs/metar_latest.json") and "t" in seen["params"]
    assert [r["time"].strftime("%H%M") for r in recs] == ["1400", "1430"]
    last = M.latest_per_airport(recs)["LBSF"]
    assert last["precip"] and last["time"] == dt.datetime(2026, 12, 6, 14, 30, tzinfo=dt.timezone.utc)
