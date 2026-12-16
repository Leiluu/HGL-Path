"""Relation semantic priors: lexical overlap + LLM relation-phrase guidance."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from .data import Example
from .llm import LLMGuidance, rule_based_guidance
from .nlp import content_tokens, normalize_text, relation_tokens, token_overlap


@dataclass
class RelationPrior:
    """Scores for every candidate relation of one question.

    Attributes
    ----------
    relations : list of candidate relation names
    lexical : raw lexical-overlap score per relation
    llm : raw LLM-guided overlap score per relation
    prob : fused prior in [0, 1]
    """

    relations: List[str]
    lexical: Dict[str, float] = field(default_factory=dict)
    llm: Dict[str, float] = field(default_factory=dict)
    prob: Dict[str, float] = field(default_factory=dict)
    tokens: Dict[str, Set[str]] = field(default_factory=dict)

    def get(self, relation: str) -> float:
        return self.prob.get(relation, 0.0)


def _normalise(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    mx = max(scores.values())
    if mx <= 1e-9:
        return {k: 0.0 for k in scores}
    return {k: v / mx for k, v in scores.items()}


def compute_relation_prior(
    ex: Example,
    guidance: Optional[LLMGuidance] = None,
    use_llm: bool = True,
    max_hops: int = 2,
    w_lex: float = 0.40,
    w_llm: float = 0.60,
    floor: float = 0.03,
) -> RelationPrior:
    relations = ex.all_relations(max_hops=max_hops)
    tokens = {r: relation_tokens(r) for r in relations}
    # inverse document frequency of relation tokens inside this question's relation inventory
    df: Dict[str, int] = {}
    for ts in tokens.values():
        for t in ts:
            df[t] = df.get(t, 0) + 1
    n = max(len(relations), 1)
    idf = {t: math.log((n + 1) / (c + 0.5)) + 1.0 for t, c in df.items()}

    q_tokens = content_tokens(ex.question, expand_synonyms=True)

    # LLM relation-phrase hypothesis tokens (expanded with the same synonym table)
    llm_tokens: Set[str] = set()
    if use_llm and guidance is not None:
        for phrase in guidance.rels:
            llm_tokens |= content_tokens(phrase, expand_synonyms=True)
        # tokens that literally appear in a relation name should also count
        for phrase in guidance.rels:
            for part in normalize_text(phrase).replace(".", " ").replace("_", " ").split():
                for t in content_tokens(part, expand_synonyms=True):
                    llm_tokens.add(t)

    lex_raw: Dict[str, float] = {}
    llm_raw: Dict[str, float] = {}
    for r in relations:
        ts = tokens[r]
        if not ts:
            lex_raw[r] = 0.0
            llm_raw[r] = 0.0
            continue
        hits_lex = [idf.get(t, 1.0) for t in ts if t in q_tokens]
        lex_raw[r] = sum(hits_lex) / (math.sqrt(len(ts)) * 3.0) if hits_lex else 0.0
        hits_llm = [idf.get(t, 1.0) for t in ts if t in llm_tokens]
        # coverage of the relation phrase by the LLM hypotheses, plus a small reward
        # for question-token support
        cov = sum(hits_llm) / (len(ts) ** 0.75 * 2.2) if hits_llm else 0.0
        llm_raw[r] = min(1.0, cov + 0.15 * lex_raw[r])

    lex_n = _normalise(lex_raw)
    llm_n = _normalise(llm_raw)
    prob: Dict[str, float] = {}
    for r in relations:
        if use_llm and guidance is not None:
            p = w_lex * lex_n.get(r, 0.0) + w_llm * llm_n.get(r, 0.0)
        else:
            p = lex_n.get(r, 0.0)
        prob[r] = max(floor, min(1.0, p))

    return RelationPrior(
        relations=relations,
        lexical=lex_raw,
        llm=llm_raw,
        prob=prob,
        tokens=tokens,
    )


def guidance_for(ex: Example, client=None, use_llm: bool = True) -> LLMGuidance:
    """Fetch LLM guidance from cache/client, falling back to rule-based output."""
    if client is not None:
        return client.guide(ex.qid, ex.question, use_cache=True)
    return rule_based_guidance(ex.question)
