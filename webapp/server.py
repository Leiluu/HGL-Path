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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # webapp/ for audit.py

from hglpath.calibrate import LogisticCalibrator  # noqa: E402
from hglpath.data import load_packaged, load_webqsp  # noqa: E402
from hglpath.llm import LLMClient  # noqa: E402
from hglpath.pipeline import apply_calibration, run_search, score_answers  # noqa: E402
from hglpath.prior import compute_relation_prior  # noqa: E402
from hglpath.retrieval import ContrastiveRetrieval  # noqa: E402
from hglpath.search import GraphStats  # noqa: E402

from audit import build_error_archive, build_evidence_graph, run_counterfactual  # noqa: E402

CFG = {"max_hops": 2, "astar_budget": 600, "mcts_sims": 300, "top_k": 20,
       "pool_size": 40, "ga_pop": 24, "ga_gens": 12, "seed": 0}

app = Flask(__name__, static_folder=os.path.join(ROOT, "webapp", "static"))
STATE: Dict = {}

DATA_DIR = os.environ.get("HGLPATH_DATA", os.path.join(ROOT, "data"))


def _load_split(parquet_name: str, key: str):
    """Full parquet split if present, otherwise the compact bundle shipped in the repo."""
    path = os.path.join(DATA_DIR, parquet_name)
    if os.path.exists(path):
        return load_webqsp(path)
    bundled = os.path.join(DATA_DIR, "webqsp_demo.json.gz")
    if os.path.exists(bundled):
        return load_packaged(bundled, key)
    raise FileNotFoundError(
        f"{parquet_name} not found in {DATA_DIR}; run python scripts/download_data.py first"
    )


def init_state() -> None:
    test = _load_split("webqsp_test0.parquet", "test")
    val = _load_split("webqsp_val.parquet", "val")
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

    archive = build_error_archive(os.path.join(ROOT, "results", "predictions.json"))
    STATE["archive"] = archive
    case_by_qid = {c["qid"]: c for c in archive["cases"]}

    # pick a few friendly demo questions with cached LLM guidance and non-trivial answers
    friendly = []
    for qid in demo_ids:
        ex = by_id[qid]
        if qid in client.cache and ex.answers and len(ex.question) < 70:
            case = case_by_qid.get(qid, {})
            friendly.append({
                "qid": qid,
                "question": ex.question,
                "answer": ex.answers[0],
                "category": case.get("category", ""),
                "category_label": case.get("category_label", ""),
                "conf": case.get("conf"),
            })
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

    def _norm(d):
        mx = max(d.values()) if d else 0.0
        if mx <= 1e-9:
            return {k: 0.0 for k in d}
        return {k: v / mx for k, v in d.items()}

    lex_n = _norm(prior.lexical)
    llm_n = _norm(prior.llm)
    top_relations = sorted(prior.prob, key=lambda r: -prior.prob[r])[:8]
    prior_table = []
    for r in sorted(prior.prob, key=lambda r: -prior.prob[r])[:8]:
        lx, lm = lex_n.get(r, 0.0), llm_n.get(r, 0.0)
        diff = abs(lx - lm)
        prior_table.append({
            "relation": r,
            "short": ".".join(r.split(".")[-2:]),
            "prob": round(float(prior.prob[r]), 3),
            "lex": round(float(lx), 3),
            "llm": round(float(lm), 3),
            "flag": "分歧" if diff >= 0.6 else ("一致" if diff <= 0.25 else "部分一致"),
        })

    shown = cands[:8]
    candidates = []
    for i, c in enumerate(shown):
        item = c.to_dict(top_paths=3)
        item["counterfactual"] = run_counterfactual(
            ex, prior, stats, guidance, STATE["retrieval"], STATE["calibrator"], paths, shown, i
        )
        candidates.append(item)

    graph = build_evidence_graph(ex, prior, shown, 0)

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
        "prior_table": prior_table,
        "candidates": candidates,
        "graph": graph,
        "abstain_threshold": 0.5,
    }
    return jsonify(payload)


@app.route("/api/errors")
def errors():
    return jsonify(STATE["archive"])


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
