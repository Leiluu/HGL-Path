"""Download the WebQSP subgraph benchmark (RoG release) through the HuggingFace mirror.

Usage:
    python scripts/download_data.py
"""
from __future__ import annotations

import os
import sys

import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE = "https://hf-mirror.com/datasets/rmanluo/RoG-webqsp/resolve/main/data"
FILES = {
    "webqsp_val.parquet": f"{BASE}/validation-00000-of-00001-6ee6adc5b154643a.parquet",
    "webqsp_test0.parquet": f"{BASE}/test-00000-of-00002-9ee8d68f7d951e1f.parquet",
}


def download(url: str, dst: str) -> None:
    if os.path.exists(dst) and os.path.getsize(dst) > 1_000_000:
        print(f"[skip] {dst} exists")
        return
    print(f"[get ] {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dst + ".part"
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
        os.replace(tmp, dst)
    print(f"[done] {dst} ({os.path.getsize(dst)/1e6:.1f} MB)")


def main() -> None:
    out_dir = os.path.join(ROOT, "data")
    os.makedirs(out_dir, exist_ok=True)
    for name, url in FILES.items():
        try:
            download(url, os.path.join(out_dir, name))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] failed to download {name}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
