# Data collection drop zone (phyphox CSVs)

Place each phyphox export as `Raw Data.csv` inside the matching folder:

- Baseline (already collected): `data/raw/iphone_walk_{slow,normal,fast}_60_sec/Data {1,2,3}/Raw Data.csv`
- Static (optional): `data/raw/iphone_walk_static_10_sec/Data {1,2,3}/Raw Data.csv`
- Cross-placement (to be collected):
  - Left pocket: `data/raw/iphone_walk_left_pocket_{slow,normal,fast}_60_sec/Data {1,2,3}/Raw Data.csv`
  - Bag: `data/raw/iphone_walk_bag_{slow,normal,fast}_60_sec/Data {1,2,3}/Raw Data.csv`
  - Handheld: `data/raw/iphone_walk_handheld_{slow,normal,fast}_60_sec/Data {1,2,3}/Raw Data.csv`

Recording protocol:
- Start each run with **~2 seconds standing still**, then walk for ~60 seconds.
- For bag/handheld, hold/carry naturally (no fixed angle required).

If you only have the phyphox `.zip` export (e.g. `Acceleration without g ... .zip`), you can drop it into the same `Data k/` folder and run:
- `./venv/bin/python scripts/phyphox_extract_zips_to_raw_data.py`

Git note:
- Everything under `data/` is treated as **local-only** and is ignored by Git by default (except `data/raw/README.md` and `data/routeA/README.md`).
- This keeps the repo small and avoids committing large recordings by accident.
