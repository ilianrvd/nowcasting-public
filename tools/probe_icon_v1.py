"""
Проба: ICON-EU след 30.11.2026 (етап 0 от плана в нишката за ICON-EU)
=====================================================================
Само чете и пише отчет. Нищо не публикува и не пипа основния пуск.

1. DWD v1 (нативна мрежа): кои полета има в /weather/nwp/v1/m/icon-eu/p/, последният рън и
   стъпките, размер и време за сваляне на един файл, вид на мрежата (eccodes gridType),
   CLAT/CLON, четене с cfgrib, стойности в най-близката клетка до петте летища.
2. Open-Meteo (/v1/dwd-icon, models=icon_eu): всяка кандидат-величина отделно — приета ли е и
   колко стойности не са празни в следващите 12 ч, за LBSF. Плюс стойностите на T 2 m при
   летищата, за да се сравнят с DWD.

Изход: Markdown в $GITHUB_STEP_SUMMARY (или stdout) и probe_icon_v1.json.

Употреба: python tools/probe_icon_v1.py
"""

import os, re, sys, json, time, datetime as dt, tempfile
import numpy as np
import requests

BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/"
OM_URL = "https://api.open-meteo.com/v1/dwd-icon"
AIRPORTS = {  # AIP ARP (static/points.json)
    "LBSF": (42.6967, 23.4114), "LBWN": (43.2322, 27.8250), "LBBG": (42.5697, 27.5153),
    "LBPD": (42.0678, 24.8508), "LBGO": (43.1514, 25.7128),
}
# Полета, които трите проекта теглеха от стария път (nowcasting-public, airport-nowcast, MultiConvect)
NEEDED_SL = ["T_2M", "TD_2M", "U_10M", "V_10M", "VMAX_10M", "VIS", "WW", "CEILING", "CLCL", "CLCT",
             "HBAS_CON", "HTOP_CON", "CAPE_ML", "LPI_CON_MAX", "TOT_PREC", "RAIN_GSP", "SNOW_GSP",
             "RAIN_CON", "SNOW_CON", "H_SNOW", "HSURF", "FR_LAND", "CLAT", "CLON"]
NEEDED_PL = ["T", "RELHUM", "FI", "U", "V"]
OM_VARS = [
    "temperature_2m", "dew_point_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m",
    "wind_gusts_10m", "visibility", "cloud_cover", "cloud_cover_low", "cloud_cover_mid",
    "precipitation", "rain", "showers", "snowfall", "snow_depth", "weather_code", "cape",
    "lightning_potential", "freezing_level_height", "convective_inhibition",
    "cloud_base", "ceiling", "convective_cloud_base", "convective_cloud_top", "updraft",
    "temperature_850hPa", "relative_humidity_925hPa", "geopotential_height_850hPa",
    "wind_speed_850hPa", "wind_direction_700hPa", "wind_speed_950hPa", "wind_speed_900hPa",
]

s = requests.Session()
s.headers["User-Agent"] = "nowcasting-public-probe/0.1"
report, result = [], {"generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                      "source": "DWD Open Data v1 (icon-eu), Open-Meteo dwd-icon"}


def out(line=""):
    report.append(line)
    print(line, flush=True)


def listing(url):
    r = s.get(url, timeout=30)
    r.raise_for_status()
    return [requests.utils.unquote(x).rstrip("/") for x in re.findall(r'href="([^"?/][^"]*)"', r.text)
            if not x.startswith("..")]


def fetch(url):
    t0 = time.monotonic()
    r = s.get(url, timeout=(10, 120))
    r.raise_for_status()
    return r.content, time.monotonic() - t0


def grib_info(raw):
    import eccodes
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as f:
        f.write(raw)
        path = f.name
    with open(path, "rb") as fh:
        gid = eccodes.codes_grib_new_from_file(fh)
        info = {k: eccodes.codes_get(gid, k) for k in
                ("gridType", "numberOfValues", "packingType", "shortName", "units", "dataDate", "dataTime")}
        for k in ("uuidOfHGrid", "numberOfGridUsed"):
            try:
                v = eccodes.codes_get(gid, k)
                info[k] = v if isinstance(v, (int, str)) else str(v)
            except Exception:
                pass
        vals = eccodes.codes_get_values(gid)
        eccodes.codes_release(gid)
    os.remove(path)
    return info, vals


def dwd():
    out("## 1. DWD v1, ICON-EU (нативна мрежа)")
    params = listing(BASE)
    result["dwd_params"] = params
    out(f"Полета в `p/`: {len(params)}")
    miss_sl = [p for p in NEEDED_SL if p not in params]
    miss_pl = [p for p in NEEDED_PL if p not in params]
    out(f"Липсват от нужните (на земята): {', '.join(miss_sl) or 'няма'}")
    out(f"Липсват от нужните (по нива): {', '.join(miss_pl) or 'няма'}")
    result["dwd_missing"] = miss_sl + miss_pl

    runs = sorted(listing(BASE + "T_2M/r/"))
    out(f"Рънове на T_2M: {', '.join(runs)}")
    run = runs[-1]
    steps = sorted(listing(f"{BASE}T_2M/r/{run}/s/"))
    out(f"Последен рън {run}: {len(steps)} стъпки, {steps[0]} … {steps[-1]}")
    result["run"], result["steps"] = run, steps

    for lvl in ("U/lvt1/100/lv1/", "T/lvt1/100/lv1/"):
        try:
            out(f"Нива `{lvl}`: {', '.join(sorted(listing(BASE + lvl), key=lambda x: int(x) if x.isdigit() else 0))}")
        except Exception as e:
            out(f"Нива `{lvl}`: грешка {e}")

    # CLAT/CLON: какви стъпки има (време-независими полета)
    coords = {}
    for p in ("CLAT", "CLON"):
        try:
            rr = sorted(listing(f"{BASE}{p}/r/"))
            ss = sorted(listing(f"{BASE}{p}/r/{rr[-1]}/s/"))
            raw, t = fetch(f"{BASE}{p}/r/{rr[-1]}/s/{ss[0]}.grib2" if not ss[0].endswith(".grib2")
                           else f"{BASE}{p}/r/{rr[-1]}/s/{ss[0]}")
            info, vals = grib_info(raw)
            coords[p] = vals
            out(f"{p}: рън {rr[-1]}, стъпки {ss}, {len(raw) / 1e6:.2f} MB за {t:.1f} s, {info}")
        except Exception as e:
            out(f"{p}: грешка {e}")

    files = {
        "T_2M": f"{BASE}T_2M/r/{run}/s/{steps[0]}",
        "LPI_CON_MAX": f"{BASE}LPI_CON_MAX/r/{run}/s/{steps[min(6, len(steps) - 1)]}",
        "CEILING": f"{BASE}CEILING/r/{run}/s/{steps[min(6, len(steps) - 1)]}",
        "U_850": f"{BASE}U/lvt1/100/lv1/85000/r/{run}/s/{steps[0]}",
    }
    t2m = None
    for name, url in files.items():
        if not url.endswith(".grib2"):
            url += ".grib2"
        try:
            raw, t = fetch(url)
            info, vals = grib_info(raw)
            out(f"{name}: {len(raw) / 1e6:.2f} MB за {t:.1f} s, {info}, min {np.nanmin(vals):.2f} max {np.nanmax(vals):.2f}")
            if name == "T_2M":
                t2m = vals
                with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as f:
                    f.write(raw)
                try:
                    import xarray as xr
                    ds = xr.open_dataset(f.name, engine="cfgrib", backend_kwargs={"indexpath": ""})
                    out(f"cfgrib чете T_2M: {dict(ds.sizes)}, променливи {list(ds.data_vars)}")
                    ds.close()
                except Exception as e:
                    out(f"cfgrib не чете T_2M: {str(e)[:200]}")
                os.remove(f.name)
        except Exception as e:
            out(f"{name}: грешка {e}")

    if t2m is not None and "CLAT" in coords and "CLON" in coords:
        lat, lon = coords["CLAT"], coords["CLON"]
        if np.nanmax(np.abs(lat)) < 4:      # в радиани
            lat, lon = np.degrees(lat), np.degrees(lon)
        out(f"CLAT {np.nanmin(lat):.2f}…{np.nanmax(lat):.2f}, CLON {np.nanmin(lon):.2f}…{np.nanmax(lon):.2f}, "
            f"клетки {lat.size}, T_2M стойности {t2m.size}")
        bg = (lat > 39) & (lat < 46.5) & (lon > 19) & (lon < 32)
        out(f"Клетки в 39–46,5 N, 19–32 E: {int(bg.sum())}")
        result["dwd_t2m_nearest"] = {}
        for icao, (la, lo) in AIRPORTS.items():
            d = (lat - la) ** 2 + ((lon - lo) * np.cos(np.radians(la))) ** 2
            k = int(np.nanargmin(d))
            v = float(t2m[k]) - 273.15
            result["dwd_t2m_nearest"][icao] = round(v, 2)
            out(f"{icao}: най-близка клетка {lat[k]:.4f} {lon[k]:.4f} ({np.sqrt(d[k]) * 111:.1f} km), T 2 m {v:.1f} °C")


def openmeteo():
    out("")
    out("## 2. Open-Meteo, icon_eu (LBSF, следващите 12 ч)")
    la, lo = AIRPORTS["LBSF"]
    res = {}
    for v in OM_VARS:
        try:
            r = s.get(OM_URL, params={"latitude": la, "longitude": lo, "hourly": v, "models": "icon_eu",
                                      "forecast_hours": 12, "timezone": "GMT"}, timeout=30)
            if r.status_code != 200:
                res[v] = f"отказ {r.status_code}: {r.json().get('reason', '')[:80]}"
            else:
                vals = r.json()["hourly"].get(v, [])
                n = sum(x is not None for x in vals)
                res[v] = f"{n}/{len(vals)} стойности" + (f", напр. {vals[0]}" if vals and vals[0] is not None else "")
        except Exception as e:
            res[v] = f"грешка {str(e)[:80]}"
        time.sleep(0.3)
    for v, txt in res.items():
        out(f"- `{v}`: {txt}")
    result["openmeteo"] = res

    # T 2 m при летищата, сега, за сравнение с DWD
    try:
        r = s.get(OM_URL, params={"latitude": ",".join(str(a[0]) for a in AIRPORTS.values()),
                                  "longitude": ",".join(str(a[1]) for a in AIRPORTS.values()),
                                  "hourly": "temperature_2m", "models": "icon_eu", "past_hours": 6,
                                  "forecast_hours": 1, "timezone": "GMT"}, timeout=30)
        r.raise_for_status()
        data = r.json()
        data = data if isinstance(data, list) else [data]
        result["openmeteo_t2m"] = {}
        for icao, d in zip(AIRPORTS, data):
            result["openmeteo_t2m"][icao] = list(zip(d["hourly"]["time"], d["hourly"]["temperature_2m"]))
            out(f"{icao}: Open-Meteo T 2 m {d['hourly']['time'][0]} … {d['hourly']['temperature_2m']}")
    except Exception as e:
        out(f"T 2 m при летищата: грешка {e}")


if __name__ == "__main__":
    for part in (dwd, openmeteo):
        try:
            part()
        except Exception as e:
            out(f"{part.__name__}: грешка {e}")
    with open("probe_icon_v1.json", "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, default=str)
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a") as f:
            f.write("\n".join(report) + "\n")
