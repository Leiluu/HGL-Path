"""Contrastive retrieval memory: similar questions with positive / negative relation evidence."""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .data import Example
from .nlp import content_tokens, relation_tokens, token_overlap
from .prior import RelationPrior


@dataclass
class MemoryEntry:
    qid: str
    question: str
    tfidf: Dict[str, float]
    positive: List[Set[str]] = field(default_factory=list)
    negative: List[Set[str]] = field(default_factory=list)


class ContrastiveRetrieval:
    """A TF-IDF nearest-neighbour memory storing gold / hard-negative relation profiles."""

    def __init__(self, top_k: int = 5, min_sim: float = 0.12, neg_weight: float = 0.5) -> None:
        self.top_k = top_k
        self.min_sim = min_sim
        self.neg_weight = neg_weight
        self.entries: List[MemoryEntry] = []
        self.idf: Dict[str, float] = {}

    # ------------------------------------------------------------------ build
    def build(self, examples: Sequence[Example], max_hops: int = 2) -> "ContrastiveRetrieval":
        docs = [content_tokens(ex.question, expand_synonyms=True) for ex in examples]
        df: Dict[str, int] = collections.Counter()
        for doc in docs:
            for t in doc:
                df[t] += 1
        n = max(len(examples), 1)
        self.idf = {t: math.log((n + 1) / (c + 0.5)) + 1.0 for t, c in df.items()}

        for ex, doc in zip(examples, docs):
            tf = collections.Counter(doc)
            vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            vec = {t: v / norm for t, v in vec.items()}

            positive: List[Set[str]] = []
            for _nodes, rels in ex.gold_paths(max_hops=max_hops):
                toks: Set[str] = set()
                for r in rels:
                    toks |= relation_tokens(r)
                if toks:
                    positive.append(toks)

            negative: List[Set[str]] = []
            gold = set(ex.answers)
            # hard negatives: high-prior paths (lexical prior) ending at non-gold nodes
            lex_prior = RelationPrior(
                relations=ex.all_relations(max_hops=max_hops),
                prob={r: 0.05 for r in ex.all_relations(max_hops=max_hops)},
            )
            # use raw token overlap against the question as a cheap prior for negative mining
            q_tokens = content_tokens(ex.question, expand_synonyms=True)
            for r in lex_prior.relations:
                rt = relation_tokens(r)
                hits = len(rt & q_tokens)
                lex_prior.prob[r] = hits / (len(rt) ** 0.5) if rt else 0.0
            mx = max(lex_prior.prob.values()) if lex_prior.prob else 1.0
            if mx > 0:
                lex_prior.prob = {r: v / mx for r, v in lex_prior.prob.items()}

            cand: List[Tuple[float, Set[str]]] = []
            frontier = [(e, (e,), ()) for e in ex.topic_entities]
            for _depth in range(1, max_hops + 1):
                nxt = []
                for node, nodes, rels in frontier:
                    for r, v in ex.neighbours(node):
                        nrels = rels + (r,)
                        score = sum(lex_prior.get(x) for x in nrels) / len(nrels)
                        if v not in gold:
                            toks: Set[str] = set()
                            for rr in nrels:
                                toks |= relation_tokens(rr)
                            if toks:
                                cand.append((score, toks))
                        nxt.append((v, nodes + (v,), nrels))
                frontier = nxt
            cand.sort(key=lambda x: -x[0])
            for _score, toks in cand[:20]:
                if not any(token_overlap(toks, p) > 0.99 for p in negative):
                    negative.append(toks)
                if len(negative) >= 3:
                    break

            self.entries.append(MemoryEntry(ex.qid, ex.question, vec, positive, negative))
        return self

    # ------------------------------------------------------------------- query
    def similarity(self, example: Example) -> List[Tuple[float, MemoryEntry]]:
        doc = content_tokens(example.question, expand_synonyms=True)
        tf = collections.Counter(doc)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        sims: List[Tuple[float, MemoryEntry]] = []
        for entry in self.entries:
            if entry.qid == example.qid:
                continue
            # cosine via sparse dot product
            dot = sum(v * entry.tfidf.get(t, 0.0) for t, v in vec.items()) / norm
            if dot >= self.min_sim:
                sims.append((dot, entry))
        sims.sort(key=lambda x: -x[0])
        return sims[: self.top_k]

    def evidence(self, example: Example, path_tokens: Set[str]) -> Tuple[float, float, float]:
        """Return (positive, negative, contrastive) evidence for a candidate path."""
        neigh = self.similarity(example)
        if not neigh:
            return 0.0, 0.0, 0.0
        total = sum(s for s, _ in neigh) or 1.0
        pos = 0.0
        neg = 0.0
        for sim, entry in neigh:
            if entry.positive:
                pos += sim * max(token_overlap(path_tokens, p) for p in entry.positive)
            if entry.negative:
                neg += sim * max(token_overlap(path_tokens, n) for n in entry.negative)
        pos /= total
        neg /= total
        contrast = pos - self.neg_weight * neg
        return pos, neg, contrast


def path_relation_tokens(rels: Sequence[str]) -> Set[str]:
    toks: Set[str] = set()
    for r in rels:
        toks |= relation_tokens(r)
    return toks
