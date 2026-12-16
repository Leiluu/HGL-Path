"""WebQSP subgraph loading and knowledge-graph utilities."""
from __future__ import annotations

import collections
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from .nlp import normalize_entity, normalize_text

Triple = Tuple[str, str, str]


@dataclass
class Example:
    """One WebQSP question together with its retrieved knowledge subgraph."""

    qid: str
    question: str
    answers: List[str]
    topic_entities: List[str]
    triples: List[Triple]
    adj: Dict[str, List[Tuple[str, str]]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.question = normalize_text(self.question)
        self.topic_entities = [normalize_entity(e) for e in self.topic_entities]
        self.answers = [normalize_entity(a) for a in self.answers]
        # de-duplicate triples while keeping order
        seen = set()
        clean: List[Triple] = []
        for h, r, t in self.triples:
            h2, t2 = normalize_entity(h), normalize_entity(t)
            r = str(r).strip()
            key = (h2, r, t2)
            if key in seen:
                continue
            seen.add(key)
            clean.append(key)
        self.triples = clean
        adj: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
        for h, r, t in clean:
            adj[h].append((r, t))
        self.adj = adj

    def neighbours(self, node: str) -> List[Tuple[str, str]]:
        return self.adj.get(node, [])

    def all_relations(self, max_hops: int = 2) -> List[str]:
        """Relations appearing on edges reachable within ``max_hops`` from a topic entity."""
        rels: Set[str] = set()
        frontier = set(self.topic_entities)
        visited = set(frontier)
        for _ in range(max_hops):
            nxt = set()
            for u in frontier:
                for r, v in self.adj.get(u, []):
                    rels.add(r)
                    if v not in visited:
                        visited.add(v)
                        nxt.add(v)
            frontier = nxt
        return sorted(rels)

    def gold_paths(self, max_hops: int = 2) -> List[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
        """Enumerate shortest gold paths (nodes, relations) from topic entities to gold answers."""
        gold = set(self.answers)
        paths: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = []
        seen = set()
        frontier = [(e, (e,), ()) for e in self.topic_entities]
        for depth in range(1, max_hops + 1):
            nxt = []
            hit_any = False
            for node, nodes, rels in frontier:
                for r, v in self.adj.get(node, []):
                    key = (nodes + (v,), rels + (r,))
                    if key in seen:
                        continue
                    seen.add(key)
                    if v in gold:
                        paths.append((nodes + (v,), rels + (r,)))
                        hit_any = True
                    nxt.append((v, nodes + (v,), rels + (r,)))
            if hit_any:
                break
            frontier = nxt
        return paths


def _as_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    try:
        return [str(v) for v in list(value)]
    except TypeError:
        return [str(value)]


def _records_to_examples(records) -> List[Example]:
    examples: List[Example] = []
    for row in records:
        examples.append(
            Example(
                qid=str(row["id"]),
                question=str(row["question"]),
                answers=_as_list(row.get("answer")),
                topic_entities=_as_list(row.get("q_entity")),
                triples=[(str(t[0]), str(t[1]), str(t[2])) for t in row["graph"]],
            )
        )
    return examples


def load_packaged(path: str, split: str) -> List[Example]:
    """Load one split from the compact bundled demo file (``data/webqsp_demo.json.gz``).

    The repository ships the 150 test questions and 206 retrieval-memory questions
    (subgraphs only) so the demo runs offline without downloading the full parquet.
    """
    import gzip
    import json

    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    return _records_to_examples(payload[split])


def load_webqsp(path: str) -> List[Example]:
    """Load a WebQSP parquet split (``validation`` or ``test``)."""
    df = pd.read_parquet(path)
    return _records_to_examples(df.to_dict("records"))


def default_data_dir() -> str:
    return os.environ.get("HGLPATH_DATA", os.path.join(os.getcwd(), "data"))
