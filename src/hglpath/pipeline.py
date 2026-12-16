"""HGL-Path inference pipeline: search -> genetic optimisation -> calibration."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calibrate import LogisticCalibrator
from .data import Example
from .genetic import genetic_optimize
from .llm import LLMGuidance
from .nlp import is_mid, normalize_entity
from .prior import RelationPrior, compute_relation_prior
from .retrieval import ContrastiveRetrieval, path_relation_tokens
from .search import (
    GraphStats,
    PathCandidate,
    aggregate_path_score,
    astar_search,
    beam_search,
    mcts_search,
    type_bonus,
)

FEATURE_NAMES: List[str] = [
    "best_prior",        # 0 best path mean relation prior
    "top3_prior",        # 1 mean of top-3 path priors
    "llm_path",          # 2 best path mean LLM-guided score
    "lex_path",          # 3 best path mean lexical score
    "hop_consist",       # 4 best path length equals LLM hop estimate
    "type_match",        # 5 surface type compatibility
    "deg_specificity",   # 6 1 - hubness penalty of the answer node
    "log_support",       # 7 log(1 + #supporting paths)
    "one_hop",           # 8 best path is single hop
    "path_len",          # 9 best path length / max_hops
    "ret_pos",           # 10 contrastive retrieval positive evidence
    "ret_neg",           # 11 contrastive retrieval negative evidence
    "ret_contrast",      # 12 pos - w * neg
    "ga_support",        # 13 answer produced by the genetic optimiser
    "max_rel_prior",     # 14 highest relation prior on the best path
    "label_like",        # 15 answer is a human-readable label (not a Freebase MID)
]
N_FEATURES = len(FEATURE_NAMES)

RAW_WEIGHTS = np.array(
    [0.48, 0.12, 0.11, 0.05, 0.04, 0.06, 0.03, 0.02, 0.0, 0.0, 0.0, 0.0, 0.08, 0.03, 0.02, 0.04],
    dtype=np.float64,
)
RAW_BIAS = 0.0


def raw_score(features: Sequence[float]) -> float:
    """Hand-weighted evidence score used before calibration."""
    f = np.asarray(features, dtype=np.float64)
    return float(max(0.0, min(1.2, RAW_BIAS + float(f @ RAW_WEIGHTS))))


@dataclass
class AnswerCandidate:
    answer: str
    raw_score: float
    features: np.ndarray
    paths: List[PathCandidate] = field(default_factory=list)
    calibrated: Optional[float] = None

    @property
    def score(self) -> float:
        return self.calibrated if self.calibrated is not None else self.raw_score

    def best_path(self) -> Optional[PathCandidate]:
        return self.paths[0] if self.paths else None

    def to_dict(self, top_paths: int = 3) -> Dict:
        return {
            "answer": self.answer,
            "raw_score": round(self.raw_score, 4),
            "calibrated": None if self.calibrated is None else round(self.calibrated, 4),
            "features": {k: round(float(v), 4) for k, v in zip(FEATURE_NAMES, self.features)},
            "paths": [
                {"nodes": list(p.nodes), "rels": list(p.rels), "prior": round(p.prior_mean, 4), "source": p.source}
                for p in self.paths[:top_paths]
            ],
        }


def run_search(
    ex: Example,
    prior: RelationPrior,
    stats: GraphStats,
    guidance: Optional[LLMGuidance],
    method: str,
    cfg: Optional[Dict] = None,
) -> Tuple[List[PathCandidate], Dict[str, float]]:
    """Return the path pool produced by the requested search/optimisation method."""
    cfg = cfg or {}
    max_hops = int(cfg.get("max_hops", 2))
    cost: Dict[str, float] = {}
    paths: List[PathCandidate] = []
    if method == "beam":
        paths, exp = beam_search(
            ex, prior, stats, guidance,
            beam_width=int(cfg.get("beam_width", 8)),
            max_hops=max_hops, top_k=int(cfg.get("top_k", 20)),
        )
        cost["expansions"] = exp
    elif method == "astar":
        paths, exp = astar_search(
            ex, prior, stats, guidance,
            max_hops=max_hops,
            expansion_budget=int(cfg.get("astar_budget", 600)),
            top_k=int(cfg.get("top_k", 20)),
            h_cost=float(cfg.get("h_cost", 0.10)),
        )
        cost["expansions"] = exp
    elif method == "mcts":
        paths, exp = mcts_search(
            ex, prior, stats, guidance,
            max_hops=max_hops,
            simulations=int(cfg.get("mcts_sims", 300)),
            top_k=int(cfg.get("top_k", 20)),
            seed=int(cfg.get("seed", 0)),
        )
        cost["expansions"] = exp
    elif method in {"hybrid", "hybrid_ga"}:
        p_a, exp_a = astar_search(
            ex, prior, stats, guidance,
            max_hops=max_hops,
            expansion_budget=int(cfg.get("astar_budget", 600)),
            top_k=int(cfg.get("top_k", 20)),
            h_cost=float(cfg.get("h_cost", 0.10)),
        )
        p_m, exp_m = mcts_search(
            ex, prior, stats, guidance,
            max_hops=max_hops,
            simulations=int(cfg.get("mcts_sims", 300)),
            top_k=int(cfg.get("top_k", 20)),
            seed=int(cfg.get("seed", 0)),
        )
        seen = set()
        for p in sorted(p_a + p_m, key=lambda x: -x.prior_mean):
            key = (p.nodes, p.rels)
            if key in seen:
                continue
            seen.add(key)
            paths.append(p)
        cost["expansions"] = exp_a + exp_m
        paths = paths[: int(cfg.get("pool_size", 30))]
        if method == "hybrid_ga":
            ga_paths, ga_stats = genetic_optimize(
                ex, prior, stats, guidance,
                seed_paths=paths,
                max_hops=max_hops,
                pop_size=int(cfg.get("ga_pop", 24)),
                generations=int(cfg.get("ga_gens", 12)),
                top_k=int(cfg.get("top_k", 20)),
                seed=int(cfg.get("seed", 0)),
            )
            cost["ga_decode_calls"] = ga_stats["decode_calls"]
            seen = {(p.nodes, p.rels) for p in paths}
            for p in ga_paths:
                key = (p.nodes, p.rels)
                if key not in seen:
                    seen.add(key)
                    paths.append(p)
            paths.sort(key=lambda x: -x.prior_mean)
            paths = paths[: int(cfg.get("pool_size", 30))]
    else:
        raise ValueError(f"unknown search method: {method}")
    return paths, cost


def _norm_dict(d: Dict[str, float]) -> Dict[str, float]:
    mx = max(d.values()) if d else 0.0
    if mx <= 1e-9:
        return {k: 0.0 for k in d}
    return {k: v / mx for k, v in d.items()}


def score_answers(
    ex: Example,
    paths: Sequence[PathCandidate],
    prior: RelationPrior,
    stats: GraphStats,
    guidance: Optional[LLMGuidance],
    retrieval: Optional[ContrastiveRetrieval] = None,
    max_hops: int = 2,
    use_retrieval: bool = True,
    top_n: int = 30,
) -> List[AnswerCandidate]:
    """Aggregate evidence for all candidate answers and compute feature vectors."""
    if not paths:
        return []
    # group paths by terminal answer
    by_answer: Dict[str, List[PathCandidate]] = {}
    for p in paths:
        by_answer.setdefault(p.answer, []).append(p)

    llm_norm = _norm_dict(prior.llm) if prior.llm else {}
    lex_norm = _norm_dict(prior.lexical) if prior.lexical else {}

    max_support = max(len(v) for v in by_answer.values())
    features_list: List[Tuple[str, np.ndarray, List[PathCandidate]]] = []

    for ans, plist in by_answer.items():
        # sort paths by full evidence score (prior + terminal bonuses)
        plist = sorted(
            plist,
            key=lambda p: -aggregate_path_score(p.nodes, p.rels, prior, stats, guidance),
        )
        best = plist[0]
        pmeans = []
        llm_means = []
        lex_means = []
        for p in plist[:5]:
            pmeans.append(sum(prior.get(r) for r in p.rels) / len(p.rels))
            llm_means.append(sum(llm_norm.get(r, 0.0) for r in p.rels) / len(p.rels))
            lex_means.append(sum(lex_norm.get(r, 0.0) for r in p.rels) / len(p.rels))
        best_prior = pmeans[0]
        top3 = float(np.mean(pmeans[:3]))
        llm_path = llm_means[0]
        lex_path = lex_means[0]
        if guidance is not None:
            hop_consist = 1.0 if len(best.rels) == guidance.hops else 0.0
        else:
            hop_consist = 0.5
        tmatch = type_bonus(ans, guidance)
        deg_spec = 1.0 - stats.deg_penalty(ans)
        log_support = float(np.log1p(len(plist)) / np.log1p(max(max_support, 2)))
        one_hop = 1.0 if len(best.rels) == 1 else 0.0
        path_len = len(best.rels) / max(max_hops, 1)
        if retrieval is not None and use_retrieval:
            toks = path_relation_tokens(best.rels)
            pos, neg, contrast = retrieval.evidence(ex, toks)
        else:
            pos, neg, contrast = 0.0, 0.0, 0.0
        ga_support = 1.0 if any(p.source == "ga" for p in plist) else 0.0
        max_rel_prior = max(prior.get(r) for r in best.rels)
        label_like = 0.0 if is_mid(ans) else 1.0

        f = np.array(
            [
                best_prior, top3, llm_path, lex_path, hop_consist, tmatch, deg_spec,
                log_support, one_hop, path_len, pos, neg, contrast, ga_support, max_rel_prior,
                label_like,
            ],
            dtype=np.float64,
        )
        features_list.append((ans, f, plist))

    # rank by raw score and keep top_n candidates
    features_list.sort(key=lambda x: -raw_score(x[1]))
    out: List[AnswerCandidate] = []
    for ans, f, plist in features_list[:top_n]:
        out.append(AnswerCandidate(answer=ans, raw_score=raw_score(f), features=f, paths=plist))
    return out


def apply_calibration(cands: List[AnswerCandidate], calibrator: Optional[LogisticCalibrator]) -> List[AnswerCandidate]:
    if calibrator is None or not cands:
        return cands
    X = np.stack([c.features for c in cands])
    probs = calibrator.predict_proba(X)
    # Calibration only attaches a calibrated probability of correctness; the
    # evidence ranking (raw score) is preserved and used for answer selection.
    for c, p in zip(cands, probs):
        c.calibrated = float(p)
    return cands


def is_correct(answer: str, gold: Sequence[str]) -> bool:
    a = normalize_entity(answer)
    return any(a == normalize_entity(g) for g in gold)
