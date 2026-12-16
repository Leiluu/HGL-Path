"""Create fixed data splits and fill the local-LLM guidance cache.

Usage:
    python scripts/build_llm_cache.py --test-size 150 --cal-size 40
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hglpath.data import load_webqsp  # noqa: E402
from hglpath.llm import LLMClient  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-size", type=int, default=150)
    ap.add_argument("--cal-size", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--offline", action="store_true", help="do not call Ollama, use cached / rule-based guidance")
    args = ap.parse_args()

    test = load_webqsp(os.path.join(ROOT, "data", "webqsp_test0.parquet"))
    val = load_webqsp(os.path.join(ROOT, "data", "webqsp_val.parquet"))
    rng = random.Random(args.seed)
    test_ids = [e.qid for e in rng.sample(test, args.test_size)]
    cal_ids = [e.qid for e in rng.sample(val, args.cal_size)]
    splits = {
        "test": test_ids,
        "calibration": cal_ids,
        "memory": [e.qid for e in val if e.qid not in set(cal_ids)],
    }
    os.makedirs(os.path.join(ROOT, "cache"), exist_ok=True)
    with open(os.path.join(ROOT, "cache", "splits.json"), "w", encoding="utf-8") as fh:
        json.dump(splits, fh, ensure_ascii=False, indent=1)

    client = LLMClient(
        model=os.environ.get("HGLPATH_LLM_MODEL", "local-vl:latest"),
        cache_path=os.path.join(ROOT, "cache", "llm_expansions.jsonl"),
    )
    by_id = {e.qid: e for e in test + val}
    targets = test_ids + cal_ids
    print(f"[info] {len(targets)} questions to annotate; ollama available={client.available()}", flush=True)
    done = 0
    t0 = time.time()
    for qid in targets:
        if qid in client.cache:
            done += 1
            continue
        ex = by_id[qid]
        if args.offline or not client.available():
            from hglpath.llm import rule_based_guidance

            g = rule_based_guidance(ex.question)
            client._append_cache(qid, g)
        else:
            g = client.guide(qid, ex.question, use_cache=True)
        done += 1
        if done % 10 == 0 or done == len(targets):
            elapsed = time.time() - t0
            print(f"[info] {done}/{len(targets)} elapsed={elapsed:.0f}s last={g.latency:.1f}s rels={g.rels[:3]}", flush=True)


if __name__ == "__main__":
    main()
