"""Inventory licensed observations from the iNaturalist research-grade GBIF dataset."""
import concurrent.futures
import random
import re
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from settings import BASE, OUT, SOURCE, SEED, candidates, read_json, save_json

API = "https://api.gbif.org/v1/occurrence/search"
PAGE = 300
MEDIA = re.compile(r"https://inaturalist-open-data\.s3(?:\.us-east-1)?\.amazonaws\.com/photos/(\d+)/original\.([a-zA-Z]+)$")
LICENSE = re.compile(r"https?://creativecommons\.org/(?:licenses/(by|by-nc)|publicdomain/(zero))/[0-9.]+/?(?:legalcode)?$")


def session():
    s = requests.Session()
    s.headers["User-Agent"] = "Taiwan-bird-backgrounds/1.0 (university course research)"
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504))))
    return s


def parse_record(raw, sp, excluded, source_id=False):
    if (raw.get("countryCode") != "TW" or raw.get("datasetKey") != SOURCE
            or raw.get("occurrenceStatus") == "ABSENT"):
        return
    if source_id and str(raw.get("taxonID")) != str(sp["id"]):
        return
    if not source_id and raw.get("species") != sp["species"]:
        return
    reference = raw.get("occurrenceID", "")
    match = re.fullmatch(r"https?://(?:www\.)?inaturalist.org/observations/(\d+)/?", reference)
    if not match or int(match[1]) in excluded:
        return
    date = raw.get("eventDate", "")[:10]
    if not date or date > "2026-12-01":
        return
    for item in raw.get("media", []):
        pic = MEDIA.fullmatch(item.get("identifier", ""))
        lic = LICENSE.fullmatch(item.get("license", ""))
        author = item.get("creator") or item.get("rightsHolder")
        if not (pic and lic and author and item.get("type") == "StillImage"):
            continue
        return dict(obs=int(match[1]), taxon=sp["id"], species=sp["species"],
                    photo=int(pic[1]), observer=raw.get("recordedBy") or author, author=author,
                    date=date, gbif=raw["key"], license=item["license"], observation_url=reference,
                    url=item["identifier"].replace("/original.", "/medium."))


def collect_species(sp, excluded, source_id=False):
    s = session()
    folder = OUT / ("catalog_by_sourceid" if source_id else "catalog") / str(sp["id"])
    def fetch(offset):
        f = folder / f"{offset:05d}.json"
        if f.exists():
            return read_json(f)
        params = dict(datasetKey=SOURCE, country="TW",
                      mediaType="StillImage", limit=PAGE, offset=offset)
        params.update({"taxonId": sp["id"]} if source_id else {"scientificName": sp["species"]})
        r = s.get(API, params=params, timeout=(15, 90))
        r.raise_for_status()
        data = r.json()
        records = [p for row in data["results"] if (p := parse_record(row, sp, excluded, source_id))]
        result = dict(url=r.url, count=data["count"], offset=offset, records=records)
        save_json(f, result)
        time.sleep(0.35)
        return result
    first = fetch(0)
    if first["count"] == 0 and not source_id:
        return collect_species(sp, excluded, source_id=True)
    offsets = list(range(PAGE, first["count"], PAGE))
    random.Random(SEED + sp["id"]).shuffle(offsets)
    pages = [first]
    missing = []
    for offset in offsets:
        try:
            pages.append(fetch(offset))
        except requests.RequestException as exc:
            print("Unavailable after retries", sp["id"], offset, type(exc).__name__, flush=True)
            missing.append(offset)
    n = sum(len(page["records"]) for page in pages)
    if missing:
        dest = OUT / "pools" / f"{sp['id']}.json"
        if not dest.exists():
            lookup = {row["obs"]: row for page in pages for row in page["records"]}
            pool = sorted(lookup.values(), key=lambda row: row["obs"])
            random.Random(SEED + sp["id"]).shuffle(pool)
            save_json(OUT / "pools" / f"{sp['id']}_coverage.json", dict(
                source=first["url"], retrieved_offsets=sorted(p["offset"] for p in pages),
                unavailable_at_freeze=sorted(missing), total_before_photo_checks=first["count"],
                usable_inventory=len(pool)))
            save_json(dest, pool)
    print(sp["id"], sp["species"], first["count"], n, flush=True)
    return dict(taxon=sp["id"], species=sp["species"], total=first["count"], candidates=n,
                unavailable_after_retries=missing)


if __name__ == "__main__":
    excluded = {r["observation_id"] for r in read_json(BASE / "smoke/sample.json")["photos"]}
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        results = list(pool.map(lambda s: collect_species(s, excluded), candidates()))
    save_json(OUT / "catalog_collection.json", results)
