"""
Ingest: ICON-EU директно от DWD Open Data (GRIB2, нативна мрежа)
================================================================
От 03.12.2026: новият поток на DWD (/weather/nwp/v1/m/icon-eu/), превърнат към старата
регулярна мрежа 0.0625° с общия модул src/ingest/icon_native.py. Старият път с регулярна
мрежа (/weather/nwp/icon-eu/grib/) спря след 30.11.2026.

Полета от ЕДИН и същ run:
  tot_prec           — общ валеж (слоест + конвективен), акумулиран (mm) → фон
  rain_con, snow_con — конвективен валеж, акумулиран от началото на run-а (mm)
  lpi_con_max        — Lightning Potential Index, максимум за изминалия час (J/kg)
  u, v на 700 hPa    — вятър за проверка на движението от радара (една стъпка)
Runs на всеки 3 ч (00..21 UTC), почасови стъпки до +51 ч,
публикуване ~2 ч 40 мин след началото на run-а.

Изход (за blending.py):
  total_mm    (T, ny, nx) — общ валеж за часа (h-1, h]
  showers_mm  (T, ny, nx) — конвективен валеж за часа (h-1, h]
  lpi         (T, ny, nx) — LPI максимум за часа (h-1, h]
  lat, lon    — възходящи 1D оси, изрязани до DOMAIN
  valid_times — краят на всеки часов прозорец
"""

import os, sys, math, shutil, time, logging
import datetime as dt
import numpy as np
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import DOMAIN, ICON_DIR, ICON_DWD
from src.ingest import icon_native as icn

logger = logging.getLogger("ingest.icon_dwd")

FIELDS = ("TOT_PREC", "RAIN_CON", "SNOW_CON", "LPI_CON_MAX")
FORECAST_HOURS = 6
MARGIN_DEG = 2.0          # поле около домейна при изрязване (≥ невидимия ръб: 150 km ≈ 1.4° lat, 1.85° lon)
_session = requests.Session()

# requests.timeout е за всяко отделно четене, не за целия файл: при бавен сървър
# (25.11.2026: ICON от DWD отне 17 мин вместо 25 сек и пускът изтече по таймаут на job-а)
# сваляне, което "капе", никога не изтича. Затова ограничаваме общото време.
FILE_TIMEOUT_S = 75        # максимум за един файл
PHASE_BUDGET_S = 330       # максимум за цялата ICON фаза (нормално ~2–3 мин, при бавен DWD ~5)
_deadline = [None]
_offline = [False]         # DWD не отговаря → само от кеша, без опити за теглене


def _download(url: str) -> bytes:
    if _offline[0]:
        raise ConnectionError("DWD недостъпен — работя само от кеша")
    t0 = time.monotonic()
    limit = FILE_TIMEOUT_S
    if _deadline[0] is not None:
        limit = min(limit, _deadline[0] - t0)
    if limit <= 0:
        raise TimeoutError("ICON: изчерпан е времевият бюджет на фазата")
    r = _session.get(url, timeout=(10, 20), stream=True)
    r.raise_for_status()
    chunks = []
    for chunk in r.iter_content(65536):
        chunks.append(chunk)
        if time.monotonic() - t0 > limit:
            r.close()
            raise TimeoutError(f"ICON: {url.rsplit('/', 1)[-1]} се тегли твърде бавно (>{limit:.0f} с)")
    return b"".join(chunks)


def _step_range(run: dt.datetime, now: dt.datetime) -> tuple[int, int]:
    """Стъпки, чиито часови прозорци покриват [now-1ч, now+6ч]."""
    h_start = (now - dt.timedelta(hours=1) - run).total_seconds() / 3600
    h_end = (now + dt.timedelta(hours=FORECAST_HOURS) - run).total_seconds() / 3600
    return max(0, math.ceil(h_start)), math.ceil(h_end) + 1


def _find_run(now: dt.datetime):
    """Най-новият run, за който всички нужни стъпки и полета са публикувани."""
    base = now.replace(minute=0, second=0, microsecond=0)
    base -= dt.timedelta(hours=base.hour % 3)
    try:
        runs = icn.list_runs("TOT_PREC")
    except Exception as e:
        logger.warning(f"  листинг на рънове: {str(e)[:160]}")
        return _cached_run(now)
    for k in range(5):
        run = base - dt.timedelta(hours=3 * k)
        s0, s1 = _step_range(run, now)
        if s1 > 48 or run not in runs:
            continue
        complete = True
        for field in FIELDS:
            try:
                have = icn.list_steps(field, run)
            except Exception as e:
                logger.warning(f"  {field}: листинг грешка {e}")
                complete = False
                break
            if not set(range(max(0, s0 - 1), s1 + 1)) <= have:
                complete = False
                break
        if complete:
            return run, s0, s1
        logger.info(f"  Run {run:%Y-%m-%d %H} UTC не е пълен — пробвам предишния")
    return None


def _cached_run(now: dt.datetime, min_ahead_h: float = 3.0):
    """DWD не отговаря (17.12.2026 10:06 UTC: connect timeout) → най-новият run в кеша
    (data/icon/dwd, actions/cache), чиито изрязани полета покриват поне до now + min_ahead_h.
    Стъпките след последната кеширана се режат — interpolate_icon ползва последния час.
    Без това пускът оставаше без ICON (Open-Meteo връща 429): без вятър 700 hPa, движение 0
    при слабо ехо и само 7 кадъра (до +60)."""
    root = os.path.join(ICON_DIR, "dwd")
    if not os.path.isdir(root):
        return None
    runs = []
    for name in os.listdir(root):
        if len(name) == 10 and name.isdigit():
            try:
                runs.append(dt.datetime.strptime(name, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc))
            except ValueError:
                pass
    for run in sorted(runs, reverse=True):
        if (now - run).total_seconds() > 12 * 3600:
            continue
        s0, s1 = _step_range(run, now)
        d = os.path.join(root, f"{run:%Y%m%d%H}")
        have = lambda s: all(os.path.exists(os.path.join(d, f"{f}_sfc_{s:03d}.npy")) for f in FIELDS)
        last = None
        for s in range(max(0, s0 - 1), s1 + 1):
            if not have(s):
                break
            last = s
        if last is None or last < s0:
            continue
        if run + dt.timedelta(hours=last) < now + dt.timedelta(hours=min_ahead_h):
            continue
        _offline[0] = True
        logger.warning(f"  DWD недостъпен — ICON от кеша: run {run:%Y-%m-%d %H} UTC, "
                       f"стъпки +{s0}..+{last} ч (до {run + dt.timedelta(hours=last):%H} UTC)")
        return run, s0, last
    logger.warning("  DWD недостъпен и в кеша няма достатъчно пълен run")
    return None


def _save_atomic(path: str, write):
    """Записва през временен файл, за да не остане половин файл при прекъсване."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def _cropped(field: str, run: dt.datetime, step: int, cache_dir: str, remap, level_hpa: int = None) -> np.ndarray:
    """Полето, превърнато към регулярната мрежа на домейна. Кеш по run: <cache_dir>/<поле>_<ниво>_<стъпка>.npy
    (~100 KB). Workflow-ът пази data/icon/dwd в actions/cache, затова всеки файл се тегли веднъж на run,
    а не на всяко пускане."""
    npy = os.path.join(cache_dir, f"{field}_{level_hpa or 'sfc'}_{step:03d}.npy")
    if os.path.exists(npy):
        try:
            return np.load(npy)
        except Exception as e:
            logger.warning(f"  ICON кеш: {os.path.basename(npy)} не се чете ({e}) — тегля наново")
    out = icn.fetch_field(field, run, step, [remap], _download, level_hpa)[0]
    out = np.ascontiguousarray(out, dtype=np.float32)
    _save_atomic(npy, lambda f: np.save(f, out))
    return out


def _load(run, step, field, cache_dir, remap):
    return _cropped(field, run, step, cache_dir, remap)


def _cleanup(keep_hours: float):
    root = os.path.join(ICON_DIR, "dwd")
    if not os.path.isdir(root):
        return
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=keep_hours)
    for d in os.listdir(root):
        try:
            t = dt.datetime.strptime(d, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
            if t < cutoff:
                shutil.rmtree(os.path.join(root, d), ignore_errors=True)
        except ValueError:
            pass



def _fetch_wind700(run: dt.datetime, t_valid: dt.datetime, cache_dir: str, remap):
    """U/V на 700 hPa за стъпката, най-близка до t_valid. None при неуспех."""
    step = int(round((t_valid - run).total_seconds() / 3600))
    out = {comp: np.nan_to_num(_cropped(comp, run, step, cache_dir, remap, 700)) for comp in ("U", "V")}
    return {"u": out["U"], "v": out["V"], "time": run + dt.timedelta(hours=step)}


def _fetch_site_winds(run: dt.datetime, s0: int, s1: int, cache_dir: str, remap):
    """
    Вятър за таблицата със стартовете, по часове s0..s1 (валидни моменти):
      u10/v10   — 10 m (m/s), моментни в часа
      gust      — VMAX_10M: максимален порив за изминалия час (m/s)
      u850/v850 — 850 hPa (m/s)
    Липсващо поле → None за него (страницата го показва като „—“).
    """
    jobs = {"u10": ("U_10M", None), "v10": ("V_10M", None), "gust": ("VMAX_10M", None),
            "u850": ("U", 850), "v850": ("V", 850)}
    steps = list(range(max(1, s0), s1 + 1))           # VMAX за стъпка 0 няма смисъл
    out = {"times": [run + dt.timedelta(hours=s) for s in steps]}
    for key, (field, lev) in jobs.items():
        try:
            out[key] = np.stack([np.nan_to_num(_cropped(field, run, s, cache_dir, remap, lev))
                                 for s in steps]).astype(np.float32)
        except Exception as e:
            logger.warning(f"  Вятър {key}: недостъпен ({str(e)[:70]})")
            out[key] = None
    return out


def fetch_icon_dwd(now: dt.datetime = None, t_wind: dt.datetime = None) -> dict | None:
    if now is None:
        now = dt.datetime.now(dt.timezone.utc)

    _deadline[0] = time.monotonic() + PHASE_BUDGET_S
    _offline[0] = False
    found = _find_run(now)
    if found is None:
        logger.error("ICON DWD: няма пълен run в последните 12 ч")
        return None
    run, s0, s1 = found
    logger.info(f"ICON DWD: run {run:%Y-%m-%d %H} UTC, стъпки +{s0}..+{s1} ч")

    cache_dir = os.path.join(ICON_DIR, "dwd", f"{run:%Y%m%d%H}")
    os.makedirs(cache_dir, exist_ok=True)

    # Теглата нативна мрежа → регулярна са общи за всички run-ове (същата мрежа 62), затова стоят в dwd/
    remap = icn.Remap.for_box(DOMAIN["lat_min"] - MARGIN_DEG, DOMAIN["lat_max"] + MARGIN_DEG,
                              DOMAIN["lon_min"] - MARGIN_DEG, DOMAIN["lon_max"] + MARGIN_DEG,
                              cache_dir=os.path.join(ICON_DIR, "dwd"))
    n_cached = sum(1 for f in os.listdir(cache_dir) if f.endswith(".npy"))
    logger.info(f"  ICON кеш: {n_cached} изрязани полета от предишни пускания")

    # Акумулиран валеж (общ и конвективен) → часови суми
    acc, acc_tot = {}, {}
    for s in range(max(0, s0 - 1), s1 + 1):
        r = _load(run, s, "RAIN_CON", cache_dir, remap)
        sn = _load(run, s, "SNOW_CON", cache_dir, remap)
        acc[s] = np.nan_to_num(r) + np.nan_to_num(sn)
        acc_tot[s] = np.nan_to_num(_load(run, s, "TOT_PREC", cache_dir, remap))

    showers, total, lpi, times = [], [], [], []
    for s in range(s0, s1 + 1):
        prev = acc.get(s - 1, np.zeros_like(acc[s]))
        showers.append(np.clip(acc[s] - prev, 0.0, None))
        prev_t = acc_tot.get(s - 1, np.zeros_like(acc_tot[s]))
        total.append(np.clip(acc_tot[s] - prev_t, 0.0, None))
        lpi.append(np.nan_to_num(_load(run, s, "LPI_CON_MAX", cache_dir, remap)))
        times.append(run + dt.timedelta(hours=s))

    showers = np.stack(showers).astype(np.float32)
    total = np.maximum(np.stack(total).astype(np.float32), showers)   # общият ≥ конвективния
    lpi = np.stack(lpi).astype(np.float32)

    logger.info(f"  Общ валеж max {total.max():.1f} mm/h, ≥0.1 mm/h в {(total >= 0.1).mean():.0%} "
                f"от полето | конвективен ≥0.1 mm/h в {(showers >= 0.1).mean():.0%}")

    # Статистика за калибровка на праговете (само във валежните зони)
    rain = showers >= ICON_DWD["core_min_showers"]
    if rain.any():
        l = lpi[rain]
        logger.info(f"  Showers max {showers.max():.1f} mm/h | LPI във валеж: "
                    f"p90={np.percentile(l, 90):.1f} p99={np.percentile(l, 99):.1f} "
                    f"max={l.max():.1f} | px с LPI≥20: {int((l >= 20).sum())}")
    else:
        logger.info(f"  Showers max {showers.max():.1f} mm/h — няма зони ≥ "
                    f"{ICON_DWD['core_min_showers']} mm/h")

    # Вятър на 700 hPa за проверка на движението (не е задължителен)
    wind700 = None
    try:
        wind700 = _fetch_wind700(run, t_wind or now, cache_dir, remap)
        wind700["lat"], wind700["lon"] = remap.lat, remap.lon
        spd = np.hypot(wind700["u"], wind700["v"]) * 1.944
        logger.info(f"  Вятър 700 hPa ({wind700['time']:%H} UTC): "
                    f"средно {spd.mean():.0f} KT, max {spd.max():.0f} KT")
    except Exception as e:
        logger.warning(f"  Вятър 700 hPa недостъпен: {str(e)[:80]} — без проверка на движението")
        wind700 = None

    # Вятър за стартовете (10 m, пориви, 850 hPa) — по часове, не е задължителен
    winds = None
    try:
        winds = _fetch_site_winds(run, s0, s1, cache_dir, remap)
        if winds.get("u10") is not None and winds.get("v10") is not None:
            sp = np.hypot(winds["u10"], winds["v10"]) * 3.6
            g = winds["gust"] * 3.6 if winds.get("gust") is not None else None
            logger.info(f"  Вятър 10 m: {len(winds['times'])} часа, средно {sp.mean():.0f} km/h, "
                        f"max {sp.max():.0f} km/h" + (f", пориви до {g.max():.0f} km/h" if g is not None else ""))
    except Exception as e:
        logger.warning(f"  Вятър за стартовете недостъпен: {str(e)[:80]}")
        winds = None

    _cleanup(ICON_DWD["keep_runs_hours"])

    return {
        "total_mm": total,
        "showers_mm": showers,
        "lpi": lpi,
        "lat": remap.lat,
        "lon": remap.lon,
        "valid_times": times,
        "run": run,
        "wind700": wind700,
        "winds": winds,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(name)s] %(message)s")
    t0 = time.monotonic()
    d = fetch_icon_dwd()
    print(f"ICON фаза: {time.monotonic() - t0:.1f} s")
    if d:
        print(f"total max {d['total_mm'].max():.2f} mm/h, lpi max {d['lpi'].max():.1f}, "
              f"u10 {'има' if d['winds'] and d['winds'].get('u10') is not None else 'няма'}, "
              f"wind700 {'има' if d['wind700'] else 'няма'}")
        print(f"Run: {d['run']}")
        print(f"showers: {d['showers_mm'].shape}  lpi: {d['lpi'].shape}")
        print(f"lat {d['lat'][0]:.3f}..{d['lat'][-1]:.3f}  "
              f"lon {d['lon'][0]:.3f}..{d['lon'][-1]:.3f}")
        print("valid:", d["valid_times"][0], "→", d["valid_times"][-1])