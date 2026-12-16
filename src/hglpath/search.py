"""Path search operators over a question subgraph: beam, A* and MCTS."""
from __future__ import annotations

import collections
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .data import Example
from .llm import LLMGuidance
from .nlp import is_mid, surface_type
from .prior import RelationPrior


@dataclass
class PathCandidate:
    nodes: Tuple[str, ...]
    rels: Tuple[str, ...]
    prior_mean: float
    source: str
    cost: float = 0.0
    visits: int = 0

    @property
    def length(self) -> int:
        return len(self.rels)

    @property
    def answer(self) -> str:
        return self.nodes[-1]


@dataclass
class GraphStats:
    in_degree: Dict[str, int] = field(default_factory=dict)
    out_degree: Dict[str, int] = field(default_factory=dict)
    max_in: int = 1
    max_out: int = 1

    @classmethod
    def from_example(cls, ex: Example) -> "GraphStats":
        indeg: Dict[str, int] = collections.Counter()
        outdeg: Dict[str, int] = collections.Counter()
        for h, r, t in ex.triples:
            outdeg[h] += 1
            indeg[t] += 1
        return cls(
            in_degree=dict(indeg),
            out_degree=dict(outdeg),
            max_in=max([1] + list(indeg.values())),
            max_out=max([1] + list(outdeg.values())),
        )

    def deg_penalty(self, node: str) -> float:
        return math.log1p(self.in_degree.get(node, 0)) / math.log1p(self.max_in)


def type_bonus(node: str, guidance: Optional[LLMGuidance]) -> float:
    """Soft compatibility between a candidate answer's surface form and the expected type."""
    if guidance is None:
        return 0.5 if not is_mid(node) else 0.0
    if is_mid(node):
        return 0.0
    want = guidance.answer_type
    got = surface_type(node)
    if want == "date":
        return 1.0 if got == "date" else 0.0
    if want == "number":
        return 1.0 if got in {"number", "date"} else 0.0
    if want == "place":
        return 1.0 if got == "place" else 0.35
    if want == "organization":
        return 1.0 if got == "organization" else 0.35
    if want == "person":
        # a named entity is the typical answer; numeric/date answers are unlikely
        return 0.20 if got in {"number", "date"} else 0.60
    return 0.5


def aggregate_path_score(
    nodes: Sequence[str],
    rels: Sequence[str],
    prior: RelationPrior,
    stats: GraphStats,
    guidance: Optional[LLMGuidance],
    w_deg: float = 0.06,
) -> float:
    """Inference-time evidence for a complete path in [0, ~1.1]."""
    p = sum(prior.get(r) for r in rels) / max(len(rels), 1)
    bonus = 0.08 * type_bonus(nodes[-1], guidance) - w_deg * stats.deg_penalty(nodes[-1])
    return p + bonus


def _rank_paths(
    paths: Sequence[PathCandidate], limit: int
) -> List[PathCandidate]:
    seen = set()
    uniq: List[PathCandidate] = []
    for p in sorted(paths, key=lambda x: -x.prior_mean):
        key = (p.nodes, p.rels)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
        if len(uniq) >= limit:
            break
    return uniq


# --------------------------------------------------------------------------- beam
def beam_search(
    ex: Example,
    prior: RelationPrior,
    stats: GraphStats,
    guidance: Optional[LLMGuidance] = None,
    beam_width: int = 8,
    max_hops: int = 2,
    top_k: int = 20,
    w_deg: float = 0.06,
) -> Tuple[List[PathCandidate], int]:
    """Classical relation-prior beam search (symbolic QA pipeline baseline)."""
    expansions = 0
    frontier = [(e,) for e in ex.topic_entities]
    goals: List[PathCandidate] = []
    frontier_rels: List[Tuple[str, ...]] = [() for _ in ex.topic_entities]
    for _depth in range(1, max_hops + 1):
        nxt: List[Tuple[Tuple[str, ...], Tuple[str, ...], float]] = []
        for nodes, rels in zip(frontier, frontier_rels):
            u = nodes[-1]
            edges = sorted(ex.neighbours(u), key=lambda rv: -prior.get(rv[0]))[: max(beam_width * 4, 40)]
            for r, v in edges:
                expansions += 1
                new_nodes = nodes + (v,)
                new_rels = rels + (r,)
                mean_p = sum(prior.get(x) for x in new_rels) / len(new_rels)
                sc = mean_p + 0.08 * type_bonus(v, guidance) - w_deg * stats.deg_penalty(v)
                goals.append(
                    PathCandidate(new_nodes, new_rels, mean_p, source="beam")
                )
                nxt.append((new_nodes, new_rels, sc))
        nxt.sort(key=lambda x: -x[2])
        nxt = nxt[:beam_width]
        frontier = [x[0] for x in nxt]
        frontier_rels = [x[1] for x in nxt]
        if not frontier:
            break
    # re-rank goals using the full evidence score (prior + terminal bonuses)
    scored = []
    for g in goals:
        s = aggregate_path_score(g.nodes, g.rels, prior, stats, guidance, w_deg=w_deg)
        scored.append(PathCandidate(g.nodes, g.rels, s, source="beam"))
    return _rank_paths(scored, top_k), expansions


# --------------------------------------------------------------------------- A*
def astar_search(
    ex: Example,
    prior: RelationPrior,
    stats: GraphStats,
    guidance: Optional[LLMGuidance] = None,
    max_hops: int = 2,
    expansion_budget: int = 600,
    top_k: int = 20,
    w_deg: float = 0.06,
    h_cost: float = 0.10,
    branch_cap: int = 120,
) -> Tuple[List[PathCandidate], int]:
    """Depth-bounded weighted A* over KG paths.

    Edge cost = 1 - P(r) + w_deg * degree_penalty(head); the heuristic estimates
    the cost of the remaining hops.  Complete paths are recorded when popped.
    """
    counter = 0
    pq: List[Tuple[float, float, int, Tuple[str, ...], Tuple[str, ...], float]] = []
    for e in ex.topic_entities:
        heapq.heappush(pq, (h_cost * max_hops, 0.0, counter, (e,), (), 0.0))
        counter += 1
    best_g: Dict[Tuple[str, Tuple[str, ...]], float] = {}
    goals: List[PathCandidate] = []
    expansions = 0
    while pq and expansions < expansion_budget:
        f, g, _, nodes, rels, _ = heapq.heappop(pq)
        depth = len(rels)
        key = (nodes[-1], rels)
        if key in best_g and g > best_g[key] + 1e-12:
            continue
        if depth >= 1:
            pmean = sum(prior.get(r) for r in rels) / depth
            goals.append(PathCandidate(nodes, rels, pmean, source="astar", cost=g))
        if depth >= max_hops:
            continue
        u = nodes[-1]
        edges = sorted(ex.neighbours(u), key=lambda rv: -prior.get(rv[0]))[:branch_cap]
        if not edges:
            continue
        expansions += 1
        for r, v in edges:
            ng = g + (1.0 - prior.get(r)) + w_deg * stats.deg_penalty(v)
            nrels = rels + (r,)
            nkey = (v, nrels)
            if nkey in best_g and ng >= best_g[nkey]:
                continue
            best_g[nkey] = ng
            nh = h_cost * (max_hops - depth - 1)
            heapq.heappush(pq, (ng + nh, ng, counter, nodes + (v,), nrels, ng))
            counter += 1
    scored = [
        PathCandidate(
            c.nodes,
            c.rels,
            aggregate_path_score(c.nodes, c.rels, prior, stats, guidance, w_deg=w_deg),
            source="astar",
            cost=c.cost,
        )
        for c in goals
    ]
    return _rank_paths(scored, top_k), expansions


# ------------------------------------------------------------------------- MCTS
class _MCTSNode:
    __slots__ = ("nodes", "rels", "parent", "prior", "untried", "children", "n", "w")

    def __init__(
        self,
        nodes: Tuple[str, ...],
        rels: Tuple[str, ...],
        parent: Optional["_MCTSNode"],
        prior: float,
        untried: Optional[List[Tuple[str, str, float]]] = None,
    ) -> None:
        self.nodes = nodes
        self.rels = rels
        self.parent = parent
        self.prior = prior
        self.untried = untried
        self.children: Dict[Tuple[str, str], "_MCTSNode"] = {}
        self.n = 0
        self.w = 0.0


def mcts_search(
    ex: Example,
    prior: RelationPrior,
    stats: GraphStats,
    guidance: Optional[LLMGuidance] = None,
    max_hops: int = 2,
    simulations: int = 300,
    top_k: int = 20,
    c_puct: float = 1.1,
    branch_cap: int = 16,
    w_deg: float = 0.06,
    seed: int = 0,
) -> Tuple[List[PathCandidate], int]:
    """PUCT-style Monte-Carlo tree search with prior-guided rollouts."""
    rng = random.Random(seed)
    trees: List[_MCTSNode] = []
    for e in ex.topic_entities:
        trees.append(_MCTSNode((e,), (), None, 1.0, _top_edges(ex, e, prior, branch_cap)))
    expansions = 0
    for sim in range(simulations):
        root = trees[sim % len(trees)]
        node = root
        # selection
        while node.untried is not None and not node.untried and node.children and len(node.rels) < max_hops:
            best, best_score = None, -1e18
            sqrt_n = math.sqrt(max(node.n, 1))
            for child in node.children.values():
                q = child.w / max(child.n, 1)
                u = c_puct * child.prior * sqrt_n / (1 + child.n)
                if q + u > best_score:
                    best, best_score = child, q + u
            if best is None:
                break
            node = best
        # expansion
        if node.untried and len(node.rels) < max_hops:
            weights = [max(edge[2], 1e-4) ** 1.5 for edge in node.untried]
            idx = _weighted_choice(rng, weights)
            r, v, p = node.untried.pop(idx)
            child = _MCTSNode(
                node.nodes + (v,),
                node.rels + (r,),
                node,
                p,
                _top_edges(ex, v, prior, branch_cap) if len(node.rels) + 1 < max_hops else [],
            )
            node.children[(r, v)] = child
            node = child
            expansions += 1
        # evaluation: prior evidence + terminal quality
        pmean = sum(prior.get(r) for r in node.rels) / max(len(node.rels), 1) if node.rels else 0.0
        value = pmean
        if node.rels:
            value += 0.08 * type_bonus(node.nodes[-1], guidance) - w_deg * stats.deg_penalty(node.nodes[-1])
            if guidance is not None and len(node.rels) == guidance.hops:
                value += 0.03
        value = max(0.0, min(1.15, value))
        # backpropagation
        cur: Optional[_MCTSNode] = node
        while cur is not None:
            cur.n += 1
            cur.w += value
            cur = cur.parent
    # collect visited complete paths
    pool: List[PathCandidate] = []
    stack = list(trees)
    while stack:
        node = stack.pop()
        stack.extend(node.children.values())
        if node.rels and node.n > 0:
            pmean = sum(prior.get(r) for r in node.rels) / len(node.rels)
            pool.append(
                PathCandidate(
                    node.nodes,
                    node.rels,
                    aggregate_path_score(node.nodes, node.rels, prior, stats, guidance, w_deg),
                    source="mcts",
                    visits=node.n,
                )
            )
    pool.sort(key=lambda x: -(x.prior_mean + 0.01 * math.log1p(x.visits)))
    return pool[:top_k], expansions


def _top_edges(
    ex: Example, node: str, prior: RelationPrior, cap: int
) -> List[Tuple[str, str, float]]:
    edges = ex.neighbours(node)
    scored = [(r, v, prior.get(r)) for r, v in edges]
    # keep the most promising relations, breaking ties by incoming degree (lower = more specific)
    scored.sort(key=lambda x: (-x[2], x[1]))
    return scored[:cap]


def _weighted_choice(rng: random.Random, weights: List[float]) -> int:
    total = sum(weights)
    r = rng.random() * total
    acc = 0.0
    for i, w in enumerate(weights):
        acc += w
        if r <= acc:
            return i
    return len(weights) - 1
