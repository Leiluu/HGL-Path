"""Reproduce the main experiments of the HGL-Path paper.

Usage:
    python scripts/run_experiments.py --split all --limit 0

Outputs
-------
results/main_results.csv       main comparison table
results/ablation_results.csv   ablation table
results/predictions.json       per-question predictions of every method
results/calibrator_*.json      few-shot calibrated feature models
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hglpath.calibrate import (  # noqa: E402
    LogisticCalibrator,
    brier_score,
    expected_calibration_error,
    risk_coverage_auc,
)
from hglpath.data import Example, load_webqsp  # noqa: E402
from hglpath.llm import LLMClient, rule_based_guidance  # noqa: E402
from hglpath.nlp import normalize_entity  # noqa: E402
from hglpath.pipeline import (  # noqa: E402
    FEATURE_NAMES,
    AnswerCandidate,
    apply_calibration,
    is_correct,
    run_search,
    score_answers,
)
from hglpath.prior import compute_relation_prior  # noqa: E402
from hglpath.retrieval import ContrastiveRetrieval  # noqa: E402
from hglpath.search import GraphStats  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CFG = {
    "max_hops": 2,
    "astar_budget": 600,
    "mcts_sims": 300,
    "beam_width": 8,
    "top_k": 20,
    "pool_size": 40,
    "ga_pop": 24,
    "ga_gens": 12,
    "seed": 0,
}


def get_guidance(ex: Example, client: LLMClient, use_llm: bool):
    if not use_llm:
        return None
    g = client.cache.get(ex.qid)
    if g is None:
        g = client.guide(ex.qid, ex.question, use_cache=True)
    return g


def run_method(
    ex: Example,
    client: LLMClient,
    method: str,
    retrieval: Optional[ContrastiveRetrieval],
    cfg: Dict,
) -> Dict:
    """Run one method on one example; returns candidates plus diagnostics."""
    use_llm = method not in {"beam_lex", "astar_lex", "mcts_lex", "hybrid_lex", "hybrid_ga_lex"}
    guid = get_guidance(ex, client, use_llm)
    prior = compute_relation_prior(ex, guid, use_llm=use_llm, max_hops=cfg["max_hops"])
    stats = GraphStats.from_example(ex)

    if method in {"beam_lex"}:
        search, use_ret = "beam", False
    elif method in {"astar_lex"}:
        search, use_ret = "astar", False
    elif method in {"mcts_lex"}:
        search, use_ret = "mcts", False
    elif method in {"hybrid_lex", "hybrid_ga_lex"}:
        search, use_ret = ("hybrid_ga" if method.endswith("ga_lex") else "hybrid"), False
    elif method == "hybrid_llm":
        search, use_ret = "hybrid", False
    elif method == "hybrid_ga_llm":
        search, use_ret = "hybrid_ga", False
    elif method in {"full", "full_no_abstain", "full_raw"}:
        search, use_ret = "hybrid_ga", True
    elif method == "full_no_ret":
        search, use_ret = "hybrid_ga", False
    else:
        raise ValueError(method)

    paths, cost = run_search(ex, prior, stats, guid, search, cfg)
    cands = score_answers(
        ex, paths, prior, stats, guid,
        retrieval=retrieval if use_ret else None,
        max_hops=cfg["max_hops"],
        use_retrieval=use_ret,
        top_n=30,
    )
    return {"cands": cands, "cost": cost, "guidance": guid, "prior": prior, "paths": paths}


def summarize(records: Sequence[Dict], conf_key: str = "conf", tau: float = 0.5) -> Dict[str, float]:
    n = len(records)
    if n == 0:
        return {}
    top1 = np.array([r["top1_correct"] for r in records], dtype=np.float64)
    conf = np.array([r[conf_key] for r in records], dtype=np.float64)
    ranks = [r["rank"] for r in records if r["rank"] is not None]
    mrr = float(sum(1.0 / r for r in ranks) / n) if n else 0.0
    answered = conf >= tau
    cov = float(answered.mean())
    sel_acc = float(top1[answered].mean()) if answered.any() else 0.0
    hr = 1.0 - sel_acc
    return {
        "n": n,
        "hits1": round(float(top1.mean()), 4),
        "mrr": round(mrr, 4),
        "pool_recall": round(float(np.mean([r["pool_recall"] for r in records])), 4),
        "avg_expansions": round(float(np.mean([r["expansions"] for r in records])), 1),
        "coverage": round(cov, 4),
        "selective_acc": round(sel_acc, 4),
        "hallucination_rate": round(hr, 4),
        "ece": round(expected_calibration_error(top1, conf), 4),
        "brier": round(brier_score(top1, conf), 4),
        "aurc": round(risk_coverage_auc(top1, conf), 4),
        "avg_conf": round(float(conf.mean()), 4),
    }


def record_for(qid: str, ex: Example, cands: Sequence[AnswerCandidate], cost: Dict, conf_key: str, tau: float) -> Dict:
    gold = ex.answers
    top = cands[0] if cands else None
    correct = bool(top and is_correct(top.answer, gold))
    rank = None
    for i, c in enumerate(cands):
        if is_correct(c.answer, gold):
            rank = i + 1
            break
    conf = (top.score if top else 0.0) if conf_key == "conf" else (top.raw_score if top else 0.0)
    return {
        "qid": qid,
        "question": ex.question,
        "gold": list(gold),
        "pred": top.answer if top else None,
        "top1_correct": correct,
        "rank": rank,
        "pool_recall": rank is not None,
        "conf": float(conf),
        "answered": bool(conf >= tau),
        "expansions": float(cost.get("expansions", 0)),
        "top_path": (top.to_dict(1)["paths"][0] if top and top.paths else None),
    }


def collect_calibration_rows(
    examples: Sequence[Example],
    client: LLMClient,
    retrieval: ContrastiveRetrieval,
    use_retrieval: bool,
    cfg: Dict,
    max_candidates: int = 15,
) -> tuple:
    X_rows, y_rows = [], []
    for ex in examples:
        out = run_method(ex, client, "full", retrieval if use_retrieval else None, {**cfg})
        # force retrieval flag consistent
        guid = out["guidance"]
        prior = out["prior"]
        stats = GraphStats.from_example(ex)
        paths, cost = run_search(ex, prior, stats, guid, "hybrid_ga", cfg)
        cands = score_answers(
            ex, paths, prior, stats, guid,
            retrieval=retrieval if use_retrieval else None,
            max_hops=cfg["max_hops"], use_retrieval=use_retrieval, top_n=max_candidates,
        )
        for c in cands[:max_candidates]:
            X_rows.append(c.features)
            y_rows.append(1.0 if is_correct(c.answer, ex.answers) else 0.0)
    return np.array(X_rows), np.array(y_rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="limit number of test questions (0 = all)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    test_all = load_webqsp(os.path.join(ROOT, "data", "webqsp_test0.parquet"))
    val_all = load_webqsp(os.path.join(ROOT, "data", "webqsp_val.parquet"))
    splits = json.load(open(os.path.join(ROOT, "cache", "splits.json"), encoding="utf-8"))
    test_by_id = {e.qid: e for e in test_all}
    val_by_id = {e.qid: e for e in val_all}

    test_ids = [q for q in splits["test"] if q in test_by_id]
    if args.limit:
        test_ids = test_ids[: args.limit]
    cal_ids = [q for q in splits["calibration"] if q in val_by_id]
    mem_ids = [q for q in splits["memory"] if q in val_by_id]

    client = LLMClient(cache_path=os.path.join(ROOT, "cache", "llm_expansions.jsonl"))
    print(f"[info] test={len(test_ids)} cal={len(cal_ids)} memory={len(mem_ids)}", flush=True)

    t0 = time.time()
    retrieval = ContrastiveRetrieval(top_k=5, min_sim=0.12, neg_weight=0.5).build(
        [val_by_id[q] for q in mem_ids]
    )
    print(f"[info] retrieval memory built: {len(retrieval.entries)} entries in {time.time()-t0:.1f}s", flush=True)

    # ---- few-shot calibration (with and without retrieval features) ----
    cal_examples = [val_by_id[q] for q in cal_ids]
    t0 = time.time()
    X, y = collect_calibration_rows(cal_examples, client, retrieval, True, CFG)
    cal_with = LogisticCalibrator(l2=1.0).fit(X, y)
    cal_with.save(os.path.join(ROOT, "results", "calibrator_full.json"))
    X2, y2 = collect_calibration_rows(cal_examples, client, retrieval, False, CFG)
    cal_without = LogisticCalibrator(l2=1.0).fit(X2, y2)
    cal_without.save(os.path.join(ROOT, "results", "calibrator_noret.json"))
    print(
        f"[info] calibrators fitted on {len(y)} rows ({int(y.sum())} positive) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # ---- test evaluation ----
    methods = [
        "beam_lex", "astar_lex", "mcts_lex", "hybrid_lex", "hybrid_ga_lex",
        "hybrid_llm", "hybrid_ga_llm", "full_no_ret", "full_raw", "full",
    ]
    records: Dict[str, List[Dict]] = defaultdict(list)
    for qi, qid in enumerate(test_ids):
        ex = test_by_id[qid]
        for method in methods:
            if method == "full_no_ret":
                out = run_method(ex, client, "full_no_ret", retrieval, CFG)
                cands = apply_calibration(out["cands"], cal_without)
                rec = record_for(qid, ex, cands, out["cost"], "conf", 0.5)
            elif method == "full":
                out = run_method(ex, client, "full", retrieval, CFG)
                cands = apply_calibration(out["cands"], cal_with)
                rec = record_for(qid, ex, cands, out["cost"], "conf", 0.5)
            elif method == "full_raw":
                out = run_method(ex, client, "full_raw", retrieval, CFG)
                rec = record_for(qid, ex, out["cands"], out["cost"], "raw", 0.6)
            else:
                out = run_method(ex, client, method, retrieval, CFG)
                # raw score confidence for uncalibrated methods
                rec = record_for(qid, ex, out["cands"], out["cost"], "raw", 0.6)
            rec["method"] = method
            records[method].append(rec)
        if (qi + 1) % 10 == 0 or qi + 1 == len(test_ids):
            print(f"[info] evaluated {qi+1}/{len(test_ids)} questions ({time.time()-t0:.0f}s)", flush=True)

    # ---- save predictions ----
    with open(os.path.join(ROOT, "results", "predictions.json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=1)

    # ---- aggregate ----
    main_methods = ["beam_lex", "astar_lex", "mcts_lex", "hybrid_ga_lex",
                    "hybrid_llm", "hybrid_ga_llm", "full_raw", "full"]
    ablation_methods = ["hybrid_llm", "hybrid_ga_llm", "full_no_ret", "full_raw", "full"]
    main_table = []
    for m in main_methods:
        s = summarize(records[m], conf_key="conf", tau=0.5)
        s["method"] = m
        main_table.append(s)
    abl_table = []
    for m in ablation_methods:
        s = summarize(records[m], conf_key="conf", tau=0.5)
        s["method"] = m
        abl_table.append(s)

    def write_csv(path, rows, cols):
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in cols})

    cols = ["method", "n", "hits1", "mrr", "pool_recall", "avg_expansions", "coverage",
            "selective_acc", "hallucination_rate", "ece", "brier", "aurc", "avg_conf"]
    write_csv(os.path.join(ROOT, "results", "main_results.csv"), main_table, cols)
    write_csv(os.path.join(ROOT, "results", "ablation_results.csv"), abl_table, cols)
    print("\n=== MAIN ===")
    for r in main_table:
        print({k: r[k] for k in cols})
    print("\n=== ABLATION ===")
    for r in abl_table:
        print({k: r[k] for k in cols})

    meta = {
        "n_test": len(test_ids),
        "n_cal": len(cal_ids),
        "n_memory": len(mem_ids),
        "feature_names": FEATURE_NAMES,
        "config": CFG,
        "calibrator_full_weights": dict(zip(FEATURE_NAMES, np.round(cal_with.w, 3).tolist())),
        "calibrator_full_bias": round(cal_with.b, 3),
    }
    with open(os.path.join(ROOT, "results", "run_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print("\n[done] results written to results/")


if __name__ == "__main__":
    main()
