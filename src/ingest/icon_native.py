"""
ICON-EU от новия поток на DWD Open Data (нативна мрежа) → регулярна мрежа 0.0625°
==================================================================================
Общ модул за проектите, които теглят ICON-EU от DWD (nowcasting-public, MultiConvect,
airport-nowcast). Самостоятелен: numpy, scipy, requests, eccodes. Източникът е тук
(ilianrvd/nowcasting-public, src/ingest/icon_native.py); другите проекти пазят копие.

Защо: след 30.11.2026 DWD не публикува ICON-EU на регулярна мрежа
(/weather/nwp/icon-eu/grib/). Новият поток е
  https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/<ПОЛЕ>/r/<рън>/s/<стъпка>.grib2
  по нива: .../p/<ПОЛЕ>/lvt1/100/lv1/<Pa>/r/<рън>/s/<стъпка>.grib2
с <рън> = 2026-12-03T15:00 и <стъпка> = PT003H00M. Файловете са GRIB2 с CCSDS, без bz2,
на нативната триъгълна мрежа (ICON-EU: мрежа 62, 768 608 клетки). Центровете на клетките
са в полетата CLAT и CLON на всеки рън (стъпка PT000H00M). VIS вече няма.
Проверено с tools/probe_icon_v1.py на 03.12.2026.

Превръщане: целевата мрежа е старата регулярна мрежа на ICON-EU (0.0625°, началo 29.5 N,
-23.5 E), изрязана до зададен правоъгълник, така че формите и координатите остават каквито
бяха. Стойността във всяка целева точка е среднопретеглена (1/d²) от трите най-близки центъра
на клетки (за кодови полета и полета със запълваща стойност — най-близката клетка, виж NEAREST_FIELDS). Теглата се смятат веднъж от
CLAT/CLON и се пазят във файл по uuid на мрежата и правоъгълника.
"""

import os, re, io, time, hashlib, logging
import datetime as dt
import numpy as np
import requests

logger = logging.getLogger("icon_native")

BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/"
GRID0 = (29.5, -23.5)       # начало на старата регулярна мрежа на ICON-EU
STEP_DEG = 0.0625
# Без смесване на стойности (най-близката клетка): кодови полета (WW) и полета със запълваща
# стойност, при които средното е безсмислено (CEILING без облак ≈ 12–16 km; HBAS/HTOP_CON = −500 без конвекция).
NEAREST_FIELDS = {"WW", "CEILING", "HBAS_CON", "HTOP_CON"}

_session = requests.Session()
_session.headers["User-Agent"] = "icon-native/0.1"


# ── адреси ────────────────────────────────────────────────────────────────

def run_str(run: dt.datetime) -> str:
    return f"{run:%Y-%m-%dT%H:%M}"


def step_str(step_h: int) -> str:
    return f"PT{step_h:03d}H00M"


def field_dir(field: str, level_hpa: int = None) -> str:
    """Папката на полето: U_10M → .../p/U_10M/, U на 850 hPa → .../p/U/lvt1/100/lv1/85000/."""
    d = f"{BASE}{field.upper()}/"
    if level_hpa is not None:
        d += f"lvt1/100/lv1/{int(level_hpa) * 100}/"
    return d


def url(field: str, run: dt.datetime, step_h: int, level_hpa: int = None) -> str:
    return f"{field_dir(field, level_hpa)}r/{run_str(run)}/s/{step_str(step_h)}.grib2"


def _listing(u: str, get=None) -> list:
    get = get or (lambda x: _session.get(x, timeout=30))
    r = get(u)
    r.raise_for_status()
    return [requests.utils.unquote(x).rstrip("/") for x in re.findall(r'href="([^"?/.][^"]*)"', r.text)]


def list_runs(field: str, level_hpa: int = None, get=None) -> set:
    """Рънове на полето, като datetime (UTC)."""
    out = set()
    for name in _listing(field_dir(field, level_hpa) + "r/", get):
        try:
            out.add(dt.datetime.strptime(name, "%Y-%m-%dT%H:%M").replace(tzinfo=dt.timezone.utc))
        except ValueError:
            pass
    return out


def list_steps(field: str, run: dt.datetime, level_hpa: int = None, get=None) -> set:
    """Стъпките на полето за рън, в часове (само цели часове)."""
    out = set()
    for name in _listing(f"{field_dir(field, level_hpa)}r/{run_str(run)}/s/", get):
        m = re.fullmatch(r"PT(\d{3})H00M\.grib2", name)
        if m:
            out.add(int(m.group(1)))
    return out


# ── декодиране ────────────────────────────────────────────────────────────

def decode(raw: bytes):
    """GRIB2 съобщение → (стойности float32, uuid на мрежата, брой стойности)."""
    import eccodes
    gid = eccodes.codes_new_from_message(raw)
    try:
        vals = eccodes.codes_get_values(gid).astype(np.float32)
        try:
            missing = eccodes.codes_get(gid, "missingValue")
            if eccodes.codes_get(gid, "bitmapPresent"):
                vals[vals == missing] = np.nan
        except Exception:
            pass
        try:
            uuid = eccodes.codes_get(gid, "uuidOfHGrid")
        except Exception:
            uuid = "unknown"
        if not isinstance(uuid, str):
            uuid = bytes(uuid).hex() if not isinstance(uuid, (int, float)) else str(uuid)
    finally:
        eccodes.codes_release(gid)
    return vals, uuid


# ── целева мрежа и тегла ──────────────────────────────────────────────────

def target_axes(lat_min, lat_max, lon_min, lon_max):
    """Възходящи оси на старата регулярна мрежа, които покриват правоъгълника."""
    i0 = int(np.floor((lat_min - GRID0[0]) / STEP_DEG))
    i1 = int(np.ceil((lat_max - GRID0[0]) / STEP_DEG))
    j0 = int(np.floor((lon_min - GRID0[1]) / STEP_DEG))
    j1 = int(np.ceil((lon_max - GRID0[1]) / STEP_DEG))
    lat = np.round(GRID0[0] + STEP_DEG * np.arange(i0, i1 + 1), 6)
    lon = np.round(GRID0[1] + STEP_DEG * np.arange(j0, j1 + 1), 6)
    return lat, lon


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


class Remap:
    """Тегла нативна мрежа → регулярни точки (мрежа или списък от точки).

    Remap.for_box(...) — правоъгълник от старата мрежа; Remap.for_points(...) — точки (lat, lon).
    apply(values, field) връща (ny, nx) за мрежа или (n,) за точки."""

    K = 3

    def __init__(self, lat_t, lon_t, shape, cache_dir, key):
        self.lat_t, self.lon_t, self.shape = lat_t, lon_t, shape
        self.cache_dir, self.key = cache_dir, key
        self.uuid = None
        self.idx = self.w = None

    @classmethod
    def for_box(cls, lat_min, lat_max, lon_min, lon_max, cache_dir):
        lat, lon = target_axes(lat_min, lat_max, lon_min, lon_max)
        lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
        key = f"box_{lat[0]:.4f}_{lat[-1]:.4f}_{lon[0]:.4f}_{lon[-1]:.4f}"
        r = cls(lat2.ravel(), lon2.ravel(), lat2.shape, cache_dir, key)
        r.lat, r.lon = lat, lon
        return r

    @classmethod
    def for_points(cls, points, cache_dir):
        pts = np.asarray(points, dtype=np.float64)
        key = "pts_" + hashlib.sha1(np.round(pts, 5).tobytes()).hexdigest()[:12]
        return cls(pts[:, 0], pts[:, 1], (len(pts),), cache_dir, key)

    def _path(self, uuid):
        return os.path.join(self.cache_dir, f"weights_{uuid[:16]}_{self.key}.npz")

    def ready(self, uuid) -> bool:
        if self.uuid == uuid and self.idx is not None:
            return True
        p = self._path(uuid)
        if os.path.exists(p):
            try:
                with np.load(p) as z:
                    self.idx, self.w, self.n = z["idx"], z["w"], int(z["n"])
                self.uuid = uuid
                return True
            except Exception as e:
                logger.warning(f"тегла {os.path.basename(p)} не се четат ({e}) — смятам наново")
        return False

    def build(self, clat, clon, uuid):
        """Тегла от центровете на клетките (градуси или радиани)."""
        from scipy.spatial import cKDTree
        clat, clon = np.asarray(clat, np.float64), np.asarray(clon, np.float64)
        if np.nanmax(np.abs(clat)) < 4:
            clat, clon = np.degrees(clat), np.degrees(clon)
        pad = 1.0
        sel = np.where((clat > self.lat_t.min() - pad) & (clat < self.lat_t.max() + pad) &
                       (clon > self.lon_t.min() - pad) & (clon < self.lon_t.max() + pad))[0]
        tree = cKDTree(_xyz(clat[sel], clon[sel]))
        d, k = tree.query(_xyz(self.lat_t, self.lon_t), k=self.K)
        w = 1.0 / np.maximum(d, 1e-9) ** 2
        w /= w.sum(axis=1, keepdims=True)
        self.idx, self.w, self.n, self.uuid = sel[k].astype(np.int32), w.astype(np.float32), clat.size, uuid
        os.makedirs(self.cache_dir, exist_ok=True)
        tmp = self._path(uuid) + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, idx=self.idx, w=self.w, n=self.n)
        os.replace(tmp, self._path(uuid))
        logger.info(f"тегла {self.key}: {self.lat_t.size} точки от {sel.size} клетки, "
                    f"най-далечна клетка {np.degrees(d.max()) * 111:.1f} km")

    def apply(self, values, field=""):
        if values.size != self.n:
            raise ValueError(f"{field}: {values.size} стойности, теглата са за {self.n}")
        if field.upper() in NEAREST_FIELDS:
            out = values[self.idx[:, 0]]
        else:
            v = values[self.idx]                       # (n, K)
            ok = np.isfinite(v)
            wsum = (self.w * ok).sum(axis=1)
            out = np.where(wsum > 0, (np.where(ok, v, 0) * self.w).sum(axis=1) / np.maximum(wsum, 1e-12), np.nan)
        return out.astype(np.float32).reshape(self.shape)


def ensure_weights(remap: Remap, run: dt.datetime, uuid: str, download):
    """Теглата за мрежата uuid: от файла или от CLAT/CLON на рън-а (теглят се само ако трябва)."""
    if remap.ready(uuid):
        return
    clat, u1 = decode(download(url("CLAT", run, 0)))
    clon, u2 = decode(download(url("CLON", run, 0)))
    if not (u1 == u2 == uuid):
        logger.warning(f"uuid на CLAT/CLON ({u1[:8]}/{u2[:8]}) ≠ на полето ({uuid[:8]})")
    remap.build(clat, clon, uuid)


def fetch_field(field, run, step_h, remaps, download, level_hpa=None):
    """Сваля едно поле и го превръща с всяко от remaps. Връща списък с масивите (по реда на remaps)."""
    vals, uuid = decode(download(url(field, run, step_h, level_hpa)))
    out = []
    for r in remaps:
        ensure_weights(r, run, uuid, download)
        out.append(r.apply(vals, field))
    return out
