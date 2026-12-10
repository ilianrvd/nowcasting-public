"""
Проба: точкови редове от MTG FCI за мъглата (EUMETSAT Data Store, eumdac)
=========================================================================
Само чете и пише отчет. Нищо не публикува и не пипа основния пуск.

Цел: дали можем да вадим яркостни температури от FCI L1c в 3×3 пиксела около точките
(летищата) без да пазим цели кадри, и колко струва това.

1. Достъп: ключът работи ли, коя е колекцията FCI L1c FDHSI, от кога има продукти
   (най-ранният продукт = начало на историята).
2. Ленти (chunks): един продукт (кадър) се състои от ~40 файла по ширина. За един кадър се
   свалят всички, мери се размерът и се намира кои ленти покриват точките.
3. Нощта: за всеки кадър през `step_min` от `night` (18Z → 06Z) се свалят само нужните ленти,
   вадят се 3×3 стойности за IR3.8, IR10.5, IR12.3 (и WV6.3), разликите IR10.5−IR3.8 и
   IR12.3−IR10.5, слънчевият зенитен ъгъл. Файловете се трият веднага.
4. Закъснение: колко след края на сканирането е наличен последният продукт.
5. Data Tailor: квота и (ако мине) една поръчка с изрязване около България — време и размер.

Изход: Markdown в $GITHUB_STEP_SUMMARY (или stdout), probe_fci_points.json, probe_fci_points.csv.

Употреба: EUMDAC_USER=… EUMDAC_PW=… \
          python tools/probe_fci_points.py [--night 2026-12-05] [--step-min 60]
"""

import os, re, sys, json, time, shutil, argparse, tempfile, datetime as dt
import numpy as np

AIRPORTS = {  # AIP ARP (static/points.json)
    "LBSF": (42.6967, 23.4114), "LBWN": (43.2322, 27.8250), "LBBG": (42.5697, 27.5153),
    "LBPD": (42.0678, 24.8508), "LBGO": (43.1514, 25.7128),
}
COLLECTION_GUESS = "EO:EUM:DAT:0662"   # FCI L1c Normal Resolution (FDHSI), 0 degree
CHANNELS = ["ir_38", "ir_105", "ir_123", "wv_63"]
ROI_NSWE = [44.5, 41.0, 22.0, 29.0]    # Bulgaria + margin, for Data Tailor

report = []
result = {"generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
          "source": "EUMETSAT Data Store (MTG FCI L1c FDHSI), eumdac; satpy fci_l1c_nc"}


def out(line=""):
    report.append(line)
    print(line, flush=True)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ") if t else None


def chunk_no(name):
    """Chunk number from an FCI L1c body file name (…_<cycle>_<chunk>.nc)."""
    m = re.search(r"_(\d{4})_(\d{4})\.nc$", name)
    return int(m.group(2)) if m else None


def find_collection(ds):
    try:
        c = ds.get_collection(COLLECTION_GUESS)
        title = str(c.title)
        if "FCI" in title and ("1c" in title.lower() or "level 1" in title.lower()):
            return c, title
    except Exception as e:
        out(f"- {COLLECTION_GUESS}: {e}")
    for c in ds.collections:
        t = str(c.title)
        if "FCI" in t and "1c" in t.lower() and "Normal Resolution" in t and "0 degree" in t:
            return c, t
    raise RuntimeError("FCI L1c FDHSI collection not found")


def download(product, entries, dest):
    """Download the given entries of a product; returns (paths, bytes, seconds)."""
    paths, nbytes, t0 = [], 0, time.time()
    for e in entries:
        p = os.path.join(dest, os.path.basename(e))
        with product.open(entry=e) as src, open(p, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        nbytes += os.path.getsize(p)
        paths.append(p)
    return paths, nbytes, time.time() - t0


def body_entries(product):
    return sorted([e for e in product.entries if "BODY" in e and e.endswith(".nc")], key=chunk_no)


def load_scene(paths, channels):
    from satpy import Scene
    scn = Scene(filenames=paths, reader="fci_l1c_nc")
    scn.load(channels, calibration="brightness_temperature", upper_right_corner="NE")
    return scn


def point_index(area, lon, lat):
    col, row = area.get_array_indices_from_lonlat(lon, lat)
    return int(row), int(col)


def window(arr, r, c):
    w = np.asarray(arr[r - 1:r + 2, c - 1:c + 2], dtype="float64")
    return w


def stats(prefix, w):
    v = w[np.isfinite(w)]
    if not v.size:
        return {f"{prefix}_c": None, f"{prefix}_mean": None, f"{prefix}_min": None, f"{prefix}_max": None}
    rd = lambda x: round(float(x), 2)
    return {f"{prefix}_c": rd(w[1, 1]) if np.isfinite(w[1, 1]) else None,
            f"{prefix}_mean": rd(v.mean()), f"{prefix}_min": rd(v.min()), f"{prefix}_max": rd(v.max())}


def sun_zenith(t, lon, lat):
    from pyorbital.astronomy import sun_zenith_angle
    return round(float(sun_zenith_angle(t.replace(tzinfo=None), lon, lat)), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--night", help="date of the evening (UTC), default: yesterday")
    ap.add_argument("--step-min", type=int, default=60)
    ap.add_argument("--tailor", default="yes")
    a = ap.parse_args()

    import eumdac
    # API v2 (eumdac >= 4): OAuth2 through EUMETSAT CAS with the account's user name and
    # password. The v1 consumer key still searches, but downloads return 403 (10.12.2026).
    user, pw = os.environ.get("EUMDAC_USER"), os.environ.get("EUMDAC_PW")
    key, secret = os.environ.get("EUMETSAT_CONSUMER_KEY"), os.environ.get("EUMETSAT_CONSUMER_SECRET")
    if user and pw:
        from eumdac.auth import Creds
        from eumdac.token import OAuth2Token
        token = OAuth2Token().set_credentials(Creds(user=user, pw=pw))
        auth_mode = "v2 (OAuth2, EUMDAC_USER)"
    elif key and secret:
        token = eumdac.AccessToken((key, secret))
        auth_mode = "v1 (consumer key)"
    else:
        out("**Няма достъп:** липсват EUMDAC_USER / EUMDAC_PW (или EUMETSAT_CONSUMER_KEY / EUMETSAT_CONSUMER_SECRET).")
        return 1
    ds = eumdac.DataStore(token)

    out("# Проба: точкови редове от MTG FCI")
    out()
    out("## 1. Достъп и история")
    out(f"- Удостоверяване: {auth_mode}")
    coll, title = find_collection(ds)
    out(f"- Колекция: `{coll}` — {title}")
    result["collection"] = {"id": str(coll), "title": title}
    try:
        first = next(iter(coll.search(dtstart=dt.datetime(2022, 1, 1), dtend=dt.datetime(2026, 1, 1),
                                      sort="start,time,1")))
        out(f"- Най-ранен продукт: {iso(first.sensing_start)} (`{first}`)")
        result["history_start"] = iso(first.sensing_start)
    except Exception as e:
        out(f"- Най-ранен продукт: не се получи ({e})")
    # yearly presence, in case sort is not honoured
    presence = {}
    for y, m in [(2024, 1), (2024, 6), (2024, 12), (2025, 1), (2025, 12), (2026, 1)]:
        t0 = dt.datetime(y, m, 15, 0, 0)
        try:
            n = len(list(coll.search(dtstart=t0, dtend=t0 + dt.timedelta(minutes=30))))
        except Exception as e:
            n = f"грешка: {e}"
        presence[f"{y}-{m:02d}-15"] = n
    out(f"- Продукти за 30 мин на 15-о число: {presence}")
    result["presence"] = presence

    now = dt.datetime.utcnow()
    night = dt.date.fromisoformat(a.night) if a.night else (now - dt.timedelta(days=1)).date()
    t_start = dt.datetime.combine(night, dt.time(18, 0))
    t_end = t_start + dt.timedelta(hours=12)
    prods = sorted(coll.search(dtstart=t_start, dtend=t_end), key=lambda p: p.sensing_start)
    out(f"- Нощта {night}: {len(prods)} продукта 18Z → 06Z")
    result["night"] = {"date": str(night), "products": len(prods)}
    if not prods:
        return 1

    tmp = tempfile.mkdtemp(prefix="fci_")
    out()
    out("## 2. Ленти (един кадър, всички файлове)")
    p0 = prods[0]
    ents = body_entries(p0)
    out(f"- Кадър {iso(p0.sensing_start)}: {len(p0.entries)} файла, от тях {len(ents)} BODY")
    sizes, needed = {}, set()
    t_all = time.time()
    total = 0
    for e in ents:
        d = tempfile.mkdtemp(dir=tmp)
        try:
            paths, nb, sec = download(p0, [e], d)
        except Exception as ex:   # e.g. 404 for a listed chunk (API v2, 10.12.2026)
            out(f"  - лента {chunk_no(e)}: не се сваля ({ex})")
            shutil.rmtree(d, ignore_errors=True)
            continue
        total += nb
        sizes[chunk_no(e)] = round(nb / 1e6, 1)
        try:
            scn = load_scene(paths, ["ir_105"])
            arr = scn["ir_105"].values
            area = scn["ir_105"].attrs["area"]
            for icao, (lat, lon) in AIRPORTS.items():
                r, c = point_index(area, lon, lat)
                if np.isfinite(window(arr, r, c)).any():
                    needed.add(chunk_no(e))
        except Exception as ex:
            out(f"  - лента {chunk_no(e)}: не се чете ({ex})")
        shutil.rmtree(d, ignore_errors=True)
    needed = sorted(needed)
    out(f"- Цял кадър: {total / 1e6:.0f} MB за {time.time() - t_all:.0f} s")
    out(f"- Ленти с точките: {needed} ({sum(sizes[n] for n in needed):.1f} MB от кадъра)")
    result["chunks"] = {"sizes_mb": sizes, "full_frame_mb": round(total / 1e6, 1), "needed": needed}
    if not needed:
        out("**Не е намерена лента с точките.**")
        return 1

    out()
    out(f"## 3. Нощта, кадър на {a.step_min} мин, само нужните ленти")
    rows, nbytes, secs, times, lags = [], 0, 0.0, [], []
    last = None
    for p in prods:
        if last and (p.sensing_start - last) < dt.timedelta(minutes=a.step_min - 1):
            continue
        last = p.sensing_start
        ents = [e for e in body_entries(p) if chunk_no(e) in needed]
        d = tempfile.mkdtemp(dir=tmp)
        try:
            paths, nb, sec = download(p, ents, d)
            nbytes += nb
            secs += sec
            scn = load_scene(paths, CHANNELS)
            area = scn["ir_105"].attrs["area"]
            t_mid = p.sensing_start + (p.sensing_end - p.sensing_start) / 2
            for icao, (lat, lon) in AIRPORTS.items():
                r, c = point_index(area, lon, lat)
                w = {ch: window(scn[ch].values, r, c) for ch in CHANNELS}
                row = {"time": iso(p.sensing_start), "id": icao, "row": r, "col": c,
                       "sza": sun_zenith(t_mid, lon, lat)}
                for ch in CHANNELS:
                    row.update(stats(ch, w[ch]))
                row.update(stats("btd_105_38", w["ir_105"] - w["ir_38"]))
                row.update(stats("btd_123_105", w["ir_123"] - w["ir_105"]))
                rows.append(row)
            times.append(p.sensing_start)
            try:
                if p.ingested:
                    lags.append((p.ingested.replace(tzinfo=None) - p.sensing_end.replace(tzinfo=None)).total_seconds() / 60)
            except Exception:
                pass
        except Exception as ex:
            out(f"- {iso(p.sensing_start)}: грешка ({ex})")
        shutil.rmtree(d, ignore_errors=True)
    n = len(times)
    if n:
        out(f"- {n} кадъра: {nbytes / 1e6:.0f} MB общо, {nbytes / 1e6 / n:.1f} MB и {secs / n:.0f} s на кадър")
        per_night_10 = nbytes / n * 72 / 1e6
        out(f"- Оценка за цяла нощ на 10 мин (72 кадъра): ≈ {per_night_10:.0f} MB сваляне, "
            f"≈ {secs / n * 72 / 60:.0f} мин")
    result["night"].update({"frames": n, "mb": round(nbytes / 1e6, 1),
                            "mb_per_frame": round(nbytes / 1e6 / max(n, 1), 2),
                            "s_per_frame": round(secs / max(n, 1), 1)})
    if rows:
        import csv
        keys = list(rows[0].keys())
        with open("probe_fci_points.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
        out(f"- Редове: {len(rows)}, колони: {len(keys)} → probe_fci_points.csv")
        out()
        out("| време | летище | sza | IR10.5 c | IR10.5−IR3.8 c / min / max | IR12.3−IR10.5 c |")
        out("|---|---|---|---|---|---|")
        for r in rows[:: max(1, len(rows) // 25)]:
            out(f"| {r['time']} | {r['id']} | {r['sza']} | {r['ir_105_c']} | "
                f"{r['btd_105_38_c']} / {r['btd_105_38_min']} / {r['btd_105_38_max']} | {r['btd_123_105_c']} |")
        result["sample"] = rows[:10]

    out()
    out("## 4. Закъснение")
    if lags:
        out(f"- Публикуване след края на сканирането (кадрите от нощта): медиана {np.median(lags):.0f} мин, "
            f"мин {min(lags):.0f}, макс {max(lags):.0f}")
        result["publication_lag_min"] = {"median": round(float(np.median(lags)), 1),
                                         "min": round(min(lags), 1), "max": round(max(lags), 1)}
    try:
        latest = sorted(coll.search(dtstart=now - dt.timedelta(hours=2), dtend=now + dt.timedelta(minutes=5)),
                        key=lambda p: p.sensing_end)[-1]
        lag = (dt.datetime.utcnow() - latest.sensing_end).total_seconds() / 60
        out(f"- Последен наличен кадър: край на сканирането {iso(latest.sensing_end)}, "
            f"сега {iso(dt.datetime.utcnow())} → ≈ {lag:.0f} мин (горна граница на закъснението)")
        result["latency_min_upper"] = round(lag, 1)
    except Exception as e:
        out(f"- не се получи ({e})")

    out()
    out("## 5. Data Tailor")
    if a.tailor != "yes":
        out("- пропуснато")
    else:
        try:
            dtl = eumdac.DataTailor(token)
            try:
                out(f"- Квота: `{json.dumps(dtl.quota, default=str)[:600]}`")
                result["tailor_quota"] = dtl.quota
            except Exception as e:
                out(f"- Квота: не се чете ({e})")
            chain = eumdac.tailor_models.Chain(product="FCIL1FDHSI", format="netcdf4",
                                               roi={"NSWE": ROI_NSWE},
                                               filter={"bands": ["ir_38", "ir_105", "ir_123"]})
            t0 = time.time()
            cust = dtl.new_customisation(prods[0], chain)
            while cust.status not in ("DONE", "FAILED", "KILLED", "INACTIVE"):
                if time.time() - t0 > 900:
                    break
                time.sleep(10)
            out(f"- Поръчка: статус {cust.status} за {time.time() - t0:.0f} s")
            if cust.status == "DONE":
                nb = 0
                for o in cust.outputs:
                    with cust.stream_output(o) as src:
                        nb += len(src.read())
                out(f"- Резултат: {nb / 1e6:.1f} MB")
                result["tailor"] = {"status": "DONE", "s": round(time.time() - t0), "mb": round(nb / 1e6, 2)}
            else:
                result["tailor"] = {"status": cust.status}
            try:
                cust.delete()
            except Exception:
                pass
        except Exception as e:
            out(f"- не се получи ({e})")
            result["tailor"] = {"error": str(e)}

    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    finally:
        with open("probe_fci_points.json", "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=1, default=str)
        summ = os.environ.get("GITHUB_STEP_SUMMARY")
        if summ:
            with open(summ, "a") as f:
                f.write("\n".join(report) + "\n")
    sys.exit(code)
