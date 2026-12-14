"""Download/read VG official images by image_id with atomic caching.

VG images are split between ``VG_100K`` and ``VG_100K_2``.  The caller supplies
an explicit image-ID list; no split is inferred from the URL directory.
Failed IDs are recorded, never replaced by COCO-ID guesses.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path

from PIL import Image


def image_urls(image_id: int):
    return [
        f"https://cs.stanford.edu/people/rak248/VG_100K/{image_id}.jpg",
        f"https://cs.stanford.edu/people/rak248/VG_100K_2/{image_id}.jpg",
    ]


def fetch_one(image_id: int, root: Path, timeout=45):
    import urllib.request
    path = root / f"{image_id}.jpg"
    if path.exists():
        try:
            with Image.open(path) as image:
                image.verify()
            return {"image_id": image_id, "status": "cached", "path": str(path)}
        except Exception:
            path.unlink()
    last = None
    for url in image_urls(image_id):
        tmp = path.with_suffix(".jpg.tmp")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "JEPA-C257/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as out:
                while True:
                    chunk = response.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
            with Image.open(tmp) as image:
                image.verify()
            tmp.replace(path)
            return {"image_id": image_id, "status": "ok", "url": url}
        except Exception as exc:  # network/HTTP/PIL all mean this URL failed
            last = f"{type(exc).__name__}:{exc}"
            tmp.unlink(missing_ok=True)
    return {"image_id": image_id, "status": "failed", "error": last}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", required=True, help="newline-separated VG image IDs")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    ids = [int(x) for x in Path(args.ids).read_text().split() if x.strip()]
    if args.limit:
        ids = ids[:int(args.limit)]
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch_one, i, root) for i in ids]
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            results.append(future.result())
            if i % 50 == 0:
                print(f"downloaded {i}/{len(ids)}", flush=True)
    results.sort(key=lambda x: x["image_id"])
    Path(args.report).write_text(
        json.dumps({"requested": len(ids), "results": results}, ensure_ascii=False, indent=2)
        + "\n", encoding="utf-8")
    counts = {}
    for result in results:
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    print(json.dumps(counts))
    return 0 if counts.get("failed", 0) == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
