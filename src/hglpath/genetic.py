"""Genetic optimisation of relation sequences (path chromosomes)."""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

from .data import Example
from .llm import LLMGuidance
from .nlp import token_overlap
from .prior import RelationPrior
from .search import GraphStats, PathCandidate, aggregate_path_score, type_bonus


def decode_sequence(
    ex: Example,
    rels: Sequence[str],
    prior: RelationPrior,
    max_paths: int = 4,
) -> List[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
    """Execute a relation sequence from the topic entities and return matching KG paths."""
    frontier: List[Tuple[str, ...]] = [(e,) for e in ex.topic_entities]
    for r in rels:
        nxt: List[Tuple[str, ...]] = []
        for nodes in frontier:
            seen = set()
            for rr, v in ex.neighbours(nodes[-1]):
                if rr == r and v not in seen:
                    seen.add(v)
                    nxt.append(nodes + (v,))
        if not nxt:
            return []
        frontier = nxt[: max_paths * 2]
    return [(nodes, tuple(rels)) for nodes in frontier[:max_paths]]


def repair_sequence(
    ex: Example,
    rels: Sequence[str],
    prior: RelationPrior,
    rng: Optional[random.Random] = None,
) -> Tuple[str, ...]:
    """Make a relation sequence executable on the graph while staying as close as possible."""
    frontier: List[Tuple[str, ...]] = [(e,) for e in ex.topic_entities]
    out: List[str] = []
    for r in rels:
        available: Dict[str, Tuple[str, ...]] = {}
        for nodes in frontier:
            for rr, v in ex.neighbours(nodes[-1]):
                available.setdefault(rr, nodes + (v,))
        if not available:
            break
        if r in available:
            chosen = r
        else:
            target_tokens = prior.tokens.get(r, set())
            best, best_score = None, -1e18
            for rr in available:
                overlap = token_overlap(prior.tokens.get(rr, set()), target_tokens)
                score = prior.get(rr) + 0.3 * overlap
                if score > best_score:
                    best, best_score = rr, score
            chosen = best  # type: ignore[assignment]
        # advance along the chosen relation, keeping up to 4 intermediate nodes
        nxt: List[Tuple[str, ...]] = []
        for nodes in frontier:
            for rr, v in ex.neighbours(nodes[-1]):
                if rr == chosen:
                    nxt.append(nodes + (v,))
        frontier = nxt[:4]
        out.append(chosen)
    return tuple(out)


def genetic_optimize(
    ex: Example,
    prior: RelationPrior,
    stats: GraphStats,
    guidance: Optional[LLMGuidance] = None,
    seed_paths: Sequence[PathCandidate] = (),
    max_hops: int = 2,
    pop_size: int = 24,
    generations: int = 12,
    elitism: int = 4,
    crossover_rate: float = 0.7,
    mutation_rate: float = 0.35,
    tournament_k: int = 3,
    top_k: int = 12,
    seed: int = 0,
    w_deg: float = 0.06,
) -> Tuple[List[PathCandidate], Dict[str, int]]:
    """Evolve relation sequences; fitness = best decoded path evidence."""
    rng = random.Random(seed)
    cache: Dict[Tuple[str, ...], float] = {}
    decode_calls = 0
    top_relations = sorted(prior.prob, key=lambda r: -prior.prob[r])[:40]

    def fitness(seq: Tuple[str, ...]) -> float:
        if not seq:
            return -1.0
        if seq in cache:
            return cache[seq]
        nonlocal decode_calls
        decode_calls += 1
        paths = decode_sequence(ex, seq, prior, max_paths=4)
        if not paths:
            cache[seq] = -1.0
            return -1.0
        best = max(
            aggregate_path_score(nodes, rs, prior, stats, guidance, w_deg=w_deg) for nodes, rs in paths
        )
        # tiny preference for compact sequences to break ties
        best -= 0.005 * (len(seq) - 1)
        cache[seq] = best
        return best

    # ------------------------------------------------------------------ init
    pop: List[Tuple[str, ...]] = []
    for p in seed_paths:
        if p.rels and p.rels not in pop:
            pop.append(tuple(p.rels))
    init_len = max(1, min(max_hops, guidance.hops if guidance is not None else max_hops))
    attempts = 0
    while len(pop) < pop_size and attempts < 400:
        attempts += 1
        length = init_len if rng.random() < 0.6 else rng.randint(1, max_hops)
        weights = [prior.get(r) ** 2 + 1e-4 for r in top_relations]
        seq = tuple(_sample(rng, top_relations, weights) for _ in range(length))
        if not decode_sequence(ex, seq, prior, max_paths=1):
            seq = repair_sequence(ex, seq, prior, rng)
        if seq and seq not in pop:
            pop.append(seq)
    if not pop:
        pop = [tuple()]

    def tournament() -> Tuple[str, ...]:
        cands = rng.sample(pop, min(tournament_k, len(pop)))
        return max(cands, key=fitness)

    for _gen in range(generations):
        scored = sorted(((fitness(s), s) for s in pop), key=lambda x: -x[0])
        next_pop: List[Tuple[str, ...]] = [s for _, s in scored[:elitism]]
        breed_attempts = 0
        while len(next_pop) < pop_size and breed_attempts < pop_size * 8:
            breed_attempts += 1
            p1 = tournament()
            child = p1
            if rng.random() < crossover_rate and len(pop) > 1:
                p2 = tournament()
                cut = rng.randint(1, max(1, min(len(p1), len(p2)) - 1)) if min(len(p1), len(p2)) > 1 else 0
                child = p1[:cut] + p2[cut:]
                if not child:
                    child = p1
            if rng.random() < mutation_rate:
                child = _mutate(child, top_relations, prior, rng, max_hops)
            # repair and cap length
            child = tuple(child[:max_hops])
            if child and not decode_sequence(ex, child, prior, max_paths=1):
                child = repair_sequence(ex, child, prior, rng)
            if child and child not in next_pop:
                next_pop.append(child)
            elif len(next_pop) >= pop_size:
                break
        pop = next_pop

    # --------------------------------------------------------------- output
    scored = sorted(((fitness(s), s) for s in pop), key=lambda x: -x[0])
    out_paths: List[PathCandidate] = []
    seen = set()
    for fit, seq in scored:
        if fit < 0:
            continue
        for nodes, rs in decode_sequence(ex, seq, prior, max_paths=4):
            key = (nodes, rs)
            if key in seen:
                continue
            seen.add(key)
            score = aggregate_path_score(nodes, rs, prior, stats, guidance, w_deg=w_deg)
            out_paths.append(PathCandidate(nodes, rs, score, source="ga", cost=fit, visits=1))
    out_paths.sort(key=lambda x: -(x.prior_mean + 0.01 * (x.cost >= 0)))
    stats_out = {"decode_calls": decode_calls, "generations": generations, "pop_size": pop_size}
    return out_paths[:top_k], stats_out


def _sample(rng: random.Random, items: List[str], weights: List[float]) -> str:
    total = sum(weights)
    r = rng.random() * total
    acc = 0.0
    for item, w in zip(items, weights):
        acc += w
        if r <= acc:
            return item
    return items[-1]


def _mutate(
    seq: Tuple[str, ...],
    pool: List[str],
    prior: RelationPrior,
    rng: random.Random,
    max_hops: int,
) -> Tuple[str, ...]:
    if not seq:
        return (rng.choice(pool),)
    seq_list = list(seq)
    op = rng.random()
    if op < 0.75 or len(seq_list) >= max_hops:
        idx = rng.randrange(len(seq_list))
        current = seq_list[idx]
        cur_tokens = prior.tokens.get(current, set())
        weights = []
        for r in pool:
            ov = token_overlap(prior.tokens.get(r, set()), cur_tokens)
            weights.append((prior.get(r) + 0.25 * ov) ** 2 + 1e-4)
        seq_list[idx] = _sample(rng, pool, weights)
    else:
        # grow a hop
        weights = [prior.get(r) ** 2 + 1e-4 for r in pool]
        seq_list.append(_sample(rng, pool, weights))
    return tuple(seq_list)
