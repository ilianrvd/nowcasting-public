# `manifest.json` — манифест за портала

Публикува се в Pages: https://ilianrvd.github.io/nowcasting-public/manifest.json. Формат `portal.manifest/1.0`, описан в [ilianrvd.github.io/docs/manifest.md](https://github.com/ilianrvd/ilianrvd.github.io/blob/main/docs/manifest.md). От него порталът и проверката на час (`health.json`) четат свежестта.

Личен проект, не е официален продукт на сертифициран доставчик. Контакт: Илиан Манафов, ilianm@mail.bg.

Пише се при всеки пуск от `tools/manifest_json.py`, след `run_nowcast.py`, в същия deploy. Стъпката не проваля пуска. В `products[]` влиза само файл, който е записан в това пускане.

`cadence_min` е 20: толкова е денем, а нощем е около 30 мин (измерено 22–29.11.2026).

| `id` | Файл | `generated_at` от | `data_time` от |
|---|---|---|---|
| `frames` | `embed/data/frames.json` | `generated_utc` | `observation_utc`, времето на композита |
| `airports` | `embed/data/airports.json` | `created` | `radar_time` |
| `metar` | `obs/metar_latest.json` | `generated_at` | `fetched_at`, последното успешно теглене от AWC |
| `synop` | `obs/synop_latest.json` | `generated_at` | `fetched_at`, последното успешно теглене от Ogimet (`cadence_min` 50) |
| `points` | `static/points.json` | — | — (`static: true`, без проверка на свежестта) |

`generated_at` на METAR и SYNOP е времето на пуска, дори когато съобщенията са от кеша. Затова колко са стари данните показва `data_time` (`fetched_at`).
