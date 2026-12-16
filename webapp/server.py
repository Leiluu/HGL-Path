"""Flask backend for the HGL-Path interactive demo.

Run:
    python webapp/server.py --port 8000
Then open http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from flask import Flask, jsonify, request, send_from_directory  # noqa: E402

from hglpath.calibrate import LogisticCalibrator  # noqa: E402
from hglpath.data import load_webqsp  # noqa: E402
from hglpath.llm import LLMClient  # noqa: E402
from hglpath.pipeline import apply_calibration, run_search, score_answers  # noqa: E402
from hglpath.prior import compute_relation_prior  # noqa: E402
from hglpath.retrieval import ContrastiveRetrieval  # noqa: E402
from hglpath.search import GraphStats  # noqa: E402

CFG = {"max_hops": 2, "astar_budget": 600, "mcts_sims": 300, "top_k": 20,
       "pool_size": 40, "ga_pop": 24, "ga_gens": 12, "seed": 0}

app = Flask(__name__, static_folder=os.path.join(ROOT, "webapp", "static"))
STATE: Dict = {}


def init_state() -> None:
    test = load_webqsp(os.path.join(ROOT, "data", "webqsp_test0.parquet"))
    val = load_webqsp(os.path.join(ROOT, "data", "webqsp_val.parquet"))
    splits = json.load(open(os.path.join(ROOT, "cache", "splits.json"), encoding="utf-8"))
    client = LLMClient(cache_path=os.path.join(ROOT, "cache", "llm_expansions.jsonl"))
    memory_ids = set(splits["memory"])
    retrieval = ContrastiveRetrieval(top_k=5, min_sim=0.12, neg_weight=0.5).build(
        [e for e in val if e.qid in memory_ids]
    )
    cal_path = os.path.join(ROOT, "results", "calibrator_full.json")
    calibrator = LogisticCalibrator.load(cal_path) if os.path.exists(cal_path) else None
    by_id = {e.qid: e for e in test}
    demo_ids = [q for q in splits["test"] if q in by_id]
    STATE.update(test_by_id=by_id, demo_ids=demo_ids, client=client, retrieval=retrieval, calibrator=calibrator)
    # pick a few friendly demo questions with cached LLM guidance and non-trivial answers
    friendly = []
    for qid in demo_ids:
        ex = by_id[qid]
        if qid in client.cache and ex.answers and len(ex.question) < 70:
            friendly.append({"qid": qid, "question": ex.question, "answer": ex.answers[0]})
        if len(friendly) >= 24:
            break
    STATE["demo"] = friendly


@app.route("/")
def index():
    return send_from_directory(os.path.join(ROOT, "webapp", "static"), "index.html")


@app.route("/api/questions")
def questions():
    return jsonify({"items": STATE["demo"]})


@app.route("/api/reason", methods=["POST"])
def reason():
    data = request.get_json(force=True, silent=True) or {}
    qid = data.get("qid")
    ex = STATE["test_by_id"].get(qid)
    if ex is None:
        return jsonify({"error": "unknown question id"}), 404
    client: LLMClient = STATE["client"]
    guidance = client.cache.get(qid)
    if guidance is None:
        guidance = client.guide(qid, ex.question, use_cache=True)
    prior = compute_relation_prior(ex, guidance, use_llm=True, max_hops=2)
    stats = GraphStats.from_example(ex)
    paths, cost = run_search(ex, prior, stats, guidance, "hybrid_ga", CFG)
    cands = score_answers(ex, paths, prior, stats, guidance, retrieval=STATE["retrieval"], top_n=12)
    cands = apply_calibration(cands, STATE["calibrator"])
    top_relations = sorted(prior.prob, key=lambda r: -prior.prob[r])[:8]
    payload = {
        "qid": qid,
        "question": ex.question,
        "gold": ex.answers,
        "guidance": guidance.to_dict(),
        "stats": {
            "topic_entities": ex.topic_entities,
            "relations": len(prior.relations),
            "paths": len(paths),
            "expansions": cost.get("expansions", 0),
            "ga_decode_calls": cost.get("ga_decode_calls", 0),
        },
        "top_relations": [{"relation": r, "prior": round(prior.prob[r], 3)} for r in top_relations],
        "candidates": [c.to_dict(top_paths=3) for c in cands[:8]],
        "abstain_threshold": 0.5,
    }
    return jsonify(payload)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "questions": len(STATE.get("demo", []))})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    init_state()
    app.run(host=args.host, port=args.port, debug=False)
