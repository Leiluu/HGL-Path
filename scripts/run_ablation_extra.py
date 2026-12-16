"""Extra ablations: full pipeline without LLM guidance / without genetic optimisation."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from hglpath.calibrate import LogisticCalibrator  # noqa: E402
from hglpath.data import load_webqsp  # noqa: E402
from hglpath.llm import LLMClient, rule_based_guidance  # noqa: E402
from hglpath.pipeline import (  # noqa: E402
    apply_calibration,
    is_correct,
    run_search,
    score_answers,
)
from hglpath.prior import compute_relation_prior  # noqa: E402
from hglpath.retrieval import ContrastiveRetrieval  # noqa: E402
from hglpath.search import GraphStats  # noqa: E402
from run_experiments import CFG, ROOT, record_for, summarize  # noqa: E402


def run_variant(ex, client, retrieval, variant: str):
    if variant == "full_lex":
        guid = None
        use_llm = False
        search = "hybrid_ga"
    elif variant == "full_noga":
        guid = client.cache.get(ex.qid) or client.guide(ex.qid, ex.question, use_cache=True)
        use_llm = True
        search = "hybrid"
    else:
        raise ValueError(variant)
    prior = compute_relation_prior(ex, guid, use_llm=use_llm, max_hops=2)
    stats = GraphStats.from_example(ex)
    paths, cost = run_search(ex, prior, stats, guid, search, CFG)
    cands = score_answers(ex, paths, prior, stats, guid, retrieval=retrieval, max_hops=2,
                          use_retrieval=True, top_n=30)
    return cands, cost


def main():
    test = {e.qid: e for e in load_webqsp(os.path.join(ROOT, "data", "webqsp_test0.parquet"))}
    val = {e.qid: e for e in load_webqsp(os.path.join(ROOT, "data", "webqsp_val.parquet"))}
    splits = json.load(open(os.path.join(ROOT, "cache", "splits.json"), encoding="utf-8"))
    client = LLMClient(cache_path=os.path.join(ROOT, "cache", "llm_expansions.jsonl"))
    retrieval = ContrastiveRetrieval(top_k=5, min_sim=0.12, neg_weight=0.5).build(
        [val[q] for q in splits["memory"]]
    )
    out = {}
    for variant in ["full_lex", "full_noga"]:
        X, y = [], []
        for qid in splits["calibration"]:
            ex = val[qid]
            cands, _ = run_variant(ex, client, retrieval, variant)
            for c in cands[:15]:
                X.append(c.features)
                y.append(1.0 if is_correct(c.answer, ex.answers) else 0.0)
        cal = LogisticCalibrator(l2=1.0).fit(np.array(X), np.array(y))
        cal.save(os.path.join(ROOT, "results", f"calibrator_{variant}.json"))
        recs = []
        for qid in splits["test"]:
            ex = test[qid]
            cands, cost = run_variant(ex, client, retrieval, variant)
            cands = apply_calibration(cands, cal)
            rec = record_for(qid, ex, cands, cost, "conf", 0.5)
            rec["method"] = variant
            recs.append(rec)
        s = summarize(recs, conf_key="conf", tau=0.5)
        s["method"] = variant
        out[variant] = {"summary": s, "records": recs}
        print(variant, s, flush=True)
    json.dump(out, open(os.path.join(ROOT, "results", "ablation_extra.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
