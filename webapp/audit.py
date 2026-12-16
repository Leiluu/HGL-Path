"""Audit-layer helpers for the HGL-Path demo.

Three system-level additions on top of the frozen experiment pipeline:

* ``build_evidence_graph``  – compact 2-hop evidence subgraph for the SVG canvas
* ``run_counterfactual``    – re-score the same pipeline after removing evidence
* ``build_error_archive``   – categorised error ledger of the 150-question test split

None of these changes the core method or the numbers in ``results/``.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence

from hglpath.data import Example
from hglpath.llm import LLMGuidance
from hglpath.nlp import is_mid, surface_type
from hglpath.pipeline import (
    AnswerCandidate,
    apply_calibration,
    is_correct,
    score_answers,
)
from hglpath.prior import RelationPrior
from hglpath.search import GraphStats, PathCandidate

GRAPH_W = 780
GRAPH_H = 330
LAYER_X = {1: [GRAPH_W / 2], 2: [86.0, GRAPH_W - 86.0], 3: [86.0, GRAPH_W / 2, GRAPH_W - 86.0]}


def _norm(d: Dict[str, float]) -> Dict[str, float]:
    mx = max(d.values()) if d else 0.0
    if mx <= 1e-9:
        return {k: 0.0 for k in d}
    return {k: v / mx for k, v in d.items()}


def _short_rel(r: str) -> str:
    return str(r).split(".")[-1]


def _short_label(s: str, n: int = 24) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def chain_str(nodes: Sequence[str], rels: Sequence[str]) -> str:
    out = [str(nodes[0])]
    for r, n in zip(rels, nodes[1:]):
        out.append(f"—{_short_rel(r)}→ {n}")
    return " ".join(out)


# ---------------------------------------------------------------------------
# Evidence subgraph
# ---------------------------------------------------------------------------
def build_evidence_graph(
    ex: Example,
    prior: RelationPrior,
    cands: Sequence[AnswerCandidate],
    selected_idx: int,
    top_candidates: int = 5,
    paths_per_candidate: int = 2,
    max_context_edges: int = 8,
) -> Dict:
    """Collect the support paths of the leading candidates into a small layered graph."""
    gold = {a.lower() for a in ex.answers}
    topics = set(ex.topic_entities)
    lex_norm = _norm(prior.lexical)
    llm_norm = _norm(prior.llm)

    chosen: List[int] = list(range(min(top_candidates, len(cands))))
    if 0 <= selected_idx < len(cands) and selected_idx not in chosen:
        chosen.append(selected_idx)

    # candidate answer -> best rank (1-based) among the collected candidates
    answer_rank: Dict[str, int] = {}
    for ci in chosen:
        ans = cands[ci].answer
        if ans not in answer_rank or ci + 1 < answer_rank[ans]:
            answer_rank[ans] = ci + 1

    nodes: Dict[str, Dict] = {}
    hops: Dict[str, set] = defaultdict(set)
    support: Counter = Counter()

    def touch(node: str, hop: int):
        if node not in nodes:
            kind_type = "mid" if is_mid(node) else surface_type(node)
            nodes[node] = {
                "id": node,
                "label": _short_label(node),
                "full": str(node),
                "type": kind_type,
                "is_topic": node in topics,
                "is_gold": node.lower() in gold,
                "is_answer": node in answer_rank,
                "rank": answer_rank.get(node),
                "support": 0,
                "layer": 0,
                "x": 0.0,
                "y": 0.0,
            }
        hops[node].add(hop)

    edges: Dict[str, Dict] = {}

    for ci in chosen:
        c = cands[ci]
        for p in c.paths[:paths_per_candidate]:
            for k, n in enumerate(p.nodes):
                hop = 0 if n in topics else k
                touch(n, hop)
            support[p.nodes[-1]] += 1
            for i, r in enumerate(p.rels):
                h, t = p.nodes[i], p.nodes[i + 1]
                if h == t:
                    continue  # self-loop adds no edge to the drawing
                key = f"{h}||{r}||{t}"
                if key not in edges:
                    edges[key] = {
                        "key": key,
                        "source": h,
                        "target": t,
                        "relation": r,
                        "short": _short_rel(r)[:30],
                        "prior": round(float(prior.get(r)), 3) if r in prior.prob else None,
                        "lex": round(float(lex_norm.get(r, 0.0)), 3),
                        "llm": round(float(llm_norm.get(r, 0.0)), 3),
                        "context": False,
                    }

    # light context: other edges of the question subgraph whose endpoints are both shown
    ctx = 0
    for h, r, t in ex.triples:
        if ctx >= max_context_edges:
            break
        if h == t or h not in nodes or t not in nodes:
            continue
        key = f"{h}||{r}||{t}"
        if key in edges:
            continue
        edges[key] = {
            "key": key,
            "source": h,
            "target": t,
            "relation": r,
            "short": _short_rel(r)[:30],
            "prior": round(float(prior.get(r)), 3) if r in prior.prob else None,
            "lex": round(float(lex_norm.get(r, 0.0)), 3),
            "llm": round(float(llm_norm.get(r, 0.0)), 3),
            "context": True,
        }
        ctx += 1

    # layered layout: layer = distance from topic entities along collected paths
    for nid, info in nodes.items():
        info["layer"] = 0 if info["is_topic"] else min(hops.get(nid, {1}))
        info["support"] = int(support.get(nid, 0))

    max_layer = max((n["layer"] for n in nodes.values()), default=0)
    n_layers = max_layer + 1
    xs = LAYER_X.get(n_layers) or [
        86.0 + i * (GRAPH_W - 172.0) / max(n_layers - 1, 1) for i in range(n_layers)
    ]
    by_layer: Dict[int, List[Dict]] = defaultdict(list)
    for info in nodes.values():
        by_layer[info["layer"]].append(info)
    for layer, items in by_layer.items():
        items.sort(key=lambda d: (d["rank"] or 99, -d["support"], d["full"]))
        k = len(items)
        spacing = min(58.0, (GRAPH_H - 72.0) / max(k - 1, 1))
        for i, info in enumerate(items):
            info["y"] = round(GRAPH_H / 2.0 + (i - (k - 1) / 2.0) * spacing, 1)
            info["x"] = round(xs[layer], 1)

    sel_answer = cands[selected_idx].answer if 0 <= selected_idx < len(cands) else None
    for info in nodes.values():
        info["selected"] = info["id"] == sel_answer

    return {
        "width": GRAPH_W,
        "height": GRAPH_H,
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
        "selected_answer": sel_answer,
        "selected_index": selected_idx,
    }


# ---------------------------------------------------------------------------
# Counterfactual probes
# ---------------------------------------------------------------------------
def _rescore(
    ex: Example,
    prior: RelationPrior,
    stats: GraphStats,
    guidance: Optional[LLMGuidance],
    retrieval,
    calibrator,
    pool: Sequence[PathCandidate],
    top_n: int = 30,
) -> List[AnswerCandidate]:
    if not pool:
        return []
    cands = score_answers(ex, pool, prior, stats, guidance, retrieval=retrieval, top_n=top_n)
    cands = apply_calibration(cands, calibrator)
    return cands


def _prob(c: AnswerCandidate) -> float:
    return float(c.calibrated if c.calibrated is not None else c.raw_score)


def run_counterfactual(
    ex: Example,
    prior: RelationPrior,
    stats: GraphStats,
    guidance: Optional[LLMGuidance],
    retrieval,
    calibrator,
    path_pool: Sequence[PathCandidate],
    cands: Sequence[AnswerCandidate],
    selected_idx: int,
) -> Optional[Dict]:
    """Remove evidence from the candidate pool and re-run scoring + calibration."""
    if not (0 <= selected_idx < len(cands)):
        return None
    c = cands[selected_idx]
    target = c.answer
    base_conf = _prob(c)
    base_rank = selected_idx + 1

    probes: List[Dict] = []

    def add_probe(kind: str, label: str, detail: str, new_pool: Sequence[PathCandidate]) -> None:
        new_cands = _rescore(ex, prior, stats, guidance, retrieval, calibrator, new_pool)
        new = next((x for x in new_cands if x.answer == target), None)
        new_conf = _prob(new) if new is not None else 0.0
        new_rank = (new_cands.index(new) + 1) if new is not None else None
        new_top = None
        if new_cands:
            t0 = new_cands[0]
            new_top = {
                "answer": t0.answer,
                "conf": round(_prob(t0), 4),
                "gold": is_correct(t0.answer, ex.answers),
            }
        probes.append(
            {
                "kind": kind,
                "label": label,
                "detail": detail,
                "new_conf": round(new_conf, 4),
                "delta": round(new_conf - base_conf, 4),
                "drop": round(base_conf - new_conf, 4),
                "survives": new is not None,
                "new_rank": new_rank,
                "new_top": new_top,
            }
        )

    top_path = c.paths[0] if c.paths else None
    if top_path is not None:
        pool_wo = [
            p for p in path_pool
            if not (tuple(p.nodes) == tuple(top_path.nodes) and tuple(p.rels) == tuple(top_path.rels))
        ]
        add_probe(
            "path_remove",
            "移除首要支撑路径",
            chain_str(top_path.nodes, top_path.rels),
            pool_wo,
        )

    n_two = sum(1 for p in path_pool if len(p.rels) > 1)
    if n_two > 0:
        pool_one = [p for p in path_pool if len(p.rels) <= 1]
        if pool_one:
            suffix = ""
            if guidance is not None and int(getattr(guidance, "hops", 0) or 0) == 1:
                suffix = "（与语义引导的 1 跳一致）"
            add_probe(
                "hop_cap",
                "跳数截断：仅保留 1 跳路径" + suffix,
                f"从候选池移除 {n_two} 条 2 跳路径，保留 {len(pool_one)} 条 1 跳路径",
                pool_one,
            )

    fragility = max((p["drop"] for p in probes), default=0.0)
    worst = max(probes, key=lambda p: p["drop"]) if probes else None

    if worst is None:
        level = "none"
        text = "该候选没有可用的支撑路径，无法执行反事实探针。"
    else:
        level = "high" if (not worst["survives"]) or fragility >= 0.30 else ("mid" if fragility >= 0.08 else "low")
        parts: List[str] = []
        for p in sorted(probes, key=lambda x: -x["drop"]):
            if p is not worst and p["drop"] < 0.03:
                continue
            seg = f"「{p['label']}」：置信度 {base_conf:.3f} → {p['new_conf']:.3f}（{'−' if p['drop'] >= 0 else '+'}{abs(p['drop']):.3f}）"
            if not p["survives"]:
                seg += "，该候选消失"
            nt = p.get("new_top")
            if nt is not None and nt["answer"] != target:
                seg += f"，首位变为 {nt['answer']}（{nt['conf']:.3f}{'，金标' if nt.get('gold') else ''}）"
            elif p["survives"]:
                seg += "，仍居首位" if p.get("new_rank") == 1 else f"，排名降至第 {p.get('new_rank')} 位"
            parts.append(seg)
        if worst["kind"] == "hop_cap":
            if level in ("high", "mid"):
                tail = "该候选的关键证据来自 2 跳路径，跳数假设变化会直接改变其置信度或去留。"
            else:
                tail = "限制为 1 跳后置信度变化很小，说明该候选不依赖多跳扩展。"
        else:
            tail = {
                "high": "证据高度集中，建议逐条复核该路径后再采信。",
                "mid": "证据存在一定脆弱性，宜结合其他候选交叉核对。",
                "low": "证据相对稳健，移除单一证据后结论基本不变。",
            }[level]
        text = "；".join(parts) + "。" + tail

    return {
        "target": target,
        "base_conf": round(base_conf, 4),
        "base_rank": base_rank,
        "probes": probes,
        "fragility": round(fragility, 4),
        "fragility_level": level,
        "text": text,
    }


# ---------------------------------------------------------------------------
# Error archive
# ---------------------------------------------------------------------------
CAT_LABELS = {
    "conf_error": "采信 · 误答",
    "over_abstain": "拒答 · 漏答",
    "correct_abstain": "拒答 · 避错",
    "hit": "采信 · 命中",
}


def build_error_archive(predictions_path: str) -> Dict:
    """Categorise every question of the 150-question ``full`` run."""
    with open(predictions_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    rows = payload.get("full", [])
    cases: List[Dict] = []
    counts: Counter = Counter()
    causes: Counter = Counter()

    for r in rows:
        ok = bool(r.get("top1_correct"))
        answered = bool(r.get("answered"))
        conf = float(r.get("conf", 0.0))
        pred = r.get("pred") or ""
        gold = r.get("gold") or []
        rank = r.get("rank")
        pooled = bool(r.get("pool_recall"))
        cause = ""
        note = ""
        if ok and answered:
            cat = "hit"
            note = "首位候选即金标，置信度高于阈值"
        elif (not ok) and answered:
            cat = "conf_error"
            if not pooled:
                cause = "未召回"
                note = "金标不在候选池内，候选首位为干扰答案"
            else:
                cause = "排序错误"
                note = f"金标在候选池内，但仅排第 {rank} 位" if rank else "金标在候选池内，排序靠后"
            causes[cause] += 1
        elif ok and (not answered):
            cat = "over_abstain"
            note = f"首位候选正确，但置信度 {conf:.3f} 低于阈值 0.50"
        else:
            cat = "correct_abstain"
            note = f"候选首位为干扰答案，置信度 {conf:.3f} 低于阈值，拒答拦下"
        counts[cat] += 1
        cases.append(
            {
                "qid": r.get("qid", ""),
                "question": r.get("question", ""),
                "gold": gold,
                "pred": pred,
                "conf": round(conf, 4),
                "answered": answered,
                "correct": ok,
                "rank": rank,
                "pool_recall": pooled,
                "category": cat,
                "category_label": CAT_LABELS[cat],
                "cause": cause,
                "note": note,
            }
        )

    # order: confident errors first (highest confidence first), then over-abstain,
    # then correct abstentions, then hits
    order = {"conf_error": 0, "over_abstain": 1, "correct_abstain": 2, "hit": 3}
    cases.sort(key=lambda c: (order[c["category"]], -c["conf"]))

    total = len(cases)
    summary = {
        "total": total,
        "hit": counts.get("hit", 0),
        "conf_error": counts.get("conf_error", 0),
        "conf_error_misrank": causes.get("排序错误", 0),
        "conf_error_missed": causes.get("未召回", 0),
        "over_abstain": counts.get("over_abstain", 0),
        "correct_abstain": counts.get("correct_abstain", 0),
    }
    return {"summary": summary, "cases": cases}
