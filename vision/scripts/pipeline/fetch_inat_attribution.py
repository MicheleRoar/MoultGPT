"""Add source URL, creator and licence metadata to every image in the dataset.

Required by the CC BY / CC BY-NC licences (attribution) and promised in the
paper's Data Availability and Ethics sections. Queries the public iNaturalist
API (no key needed), 200 observations per request, ~1 request/s.

Output: vision/data/inat_raw/inat_attribution.csv
  observation_id, photo_id, observation_url, photo_url, creator_login,
  creator_name, attribution, license_api, license_dataset, license_match,
  photo_found

Rows with photo_found=False or license_match=False must be checked by hand
before redistributing those images (photo removed or licence changed since
download).

Usage (from vision/):
    python scripts/pipeline/fetch_inat_attribution.py
"""
import time
from pathlib import Path

import pandas as pd
import requests

VISION_DIR = Path(__file__).resolve().parents[2]
IN_CSV = VISION_DIR / "data" / "inat_raw" / "inat_dataset.csv"
OUT_CSV = VISION_DIR / "data" / "inat_raw" / "inat_attribution.csv"
API = "https://api.inaturalist.org/v1/observations"
BATCH = 200
HEADERS = {"User-Agent": "MoultGPT-dataset-attribution (moulting.org)"}


def norm_license(s):
    return (str(s).strip().lower() if s is not None and str(s) != "nan" else None)


def main():
    df = pd.read_csv(IN_CSV)
    obs_ids = sorted(df["observation_id"].unique().tolist())
    photos = {}  # photo_id -> metadata
    observations = {}
    for i in range(0, len(obs_ids), BATCH):
        chunk = obs_ids[i:i + BATCH]
        for attempt in range(5):
            r = requests.get(API, params={"id": ",".join(map(str, chunk)), "per_page": BATCH},
                             headers=HEADERS, timeout=60)
            if r.status_code == 200:
                break
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        for o in r.json().get("results", []):
            user = o.get("user") or {}
            observations[o["id"]] = {
                "observation_url": o.get("uri") or f"https://www.inaturalist.org/observations/{o['id']}",
                "creator_login": user.get("login"),
                "creator_name": user.get("name") or user.get("login"),
            }
            for p in o.get("photos", []):
                url = p.get("url") or ""
                photos[p["id"]] = {
                    "photo_url": url.replace("/square.", "/original.") if url else None,
                    "attribution": p.get("attribution"),
                    "license_api": norm_license(p.get("license_code")),
                }
        print(f"fetched {min(i + BATCH, len(obs_ids))}/{len(obs_ids)} observations")
        time.sleep(1.0)

    rows = []
    for _, row in df.iterrows():
        o = observations.get(row["observation_id"], {})
        p = photos.get(row["photo_id"], {})
        lic_ds = norm_license(row.get("photo_license"))
        rows.append({
            "observation_id": row["observation_id"],
            "photo_id": row["photo_id"],
            "observation_url": o.get("observation_url",
                                     f"https://www.inaturalist.org/observations/{row['observation_id']}"),
            "photo_url": p.get("photo_url"),
            "creator_login": o.get("creator_login"),
            "creator_name": o.get("creator_name"),
            "attribution": p.get("attribution"),
            "license_api": p.get("license_api"),
            "license_dataset": lic_ds,
            "license_match": (p.get("license_api") == lic_ds) if p else False,
            "photo_found": bool(p),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"saved -> {OUT_CSV}  rows={len(out)}")
    print(f"photos not found any more: {(~out['photo_found']).sum()}")
    print(f"licence changed since download: {(out['photo_found'] & ~out['license_match']).sum()}")
    print(out["license_api"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
