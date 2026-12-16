"""Local large-language-model guidance with an on-disk cache.

The framework only needs a tiny structured signal from the LLM for each
question: a few relation-phrase hypotheses, the expected answer type and the
estimated number of hops.  Any Ollama-compatible model can be used; when no
server is available the module falls back to a transparent rule-based
analogue so that every experiment remains reproducible offline.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import requests

PROMPT_TEMPLATE = """You help a knowledge-graph QA system over Freebase-style relations (e.g. people.person.place_of_birth, film.film.directed_by). For the question, reply ONLY with one compact JSON object with keys: "rels": up to 5 short phrases describing the relation(s) that answer the question, using words likely to appear in relation names; "type": one of person, place, date, number, organization, other; "hops": estimated number of relation hops (1 or 2). No explanation.
Question: {question}"""


@dataclass
class LLMGuidance:
    rels: List[str] = field(default_factory=list)
    answer_type: str = "other"
    hops: int = 1
    source: str = "rule"
    latency: float = 0.0
    raw: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "LLMGuidance":
        return cls(
            rels=list(d.get("rels", [])),
            answer_type=str(d.get("type", d.get("answer_type", "other"))),
            hops=int(d.get("hops", 1) or 1),
            source=str(d.get("source", "cache")),
            latency=float(d.get("latency", 0.0)),
            raw=str(d.get("raw", "")),
        )


class LLMClient:
    """Minimal Ollama /api/generate client for the ``local-vl`` Qwen model."""

    def __init__(
        self,
        model: str = "local-vl:latest",
        host: str = "http://127.0.0.1:11434",
        cache_path: Optional[str] = None,
        timeout: int = 180,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.cache_path = cache_path
        self.cache: Dict[str, LLMGuidance] = {}
        if cache_path and os.path.exists(cache_path):
            self._load_cache()

    # ------------------------------------------------------------------ cache
    def _load_cache(self) -> None:
        with open(self.cache_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                qid = str(rec.get("id"))
                self.cache[qid] = LLMGuidance.from_dict(rec)

    def _append_cache(self, qid: str, g: LLMGuidance) -> None:
        self.cache[qid] = g
        if not self.cache_path:
            return
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        rec = {"id": qid, **g.to_dict()}
        with open(self.cache_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------- call
    def available(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=2)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def _parse(self, raw: str) -> Optional[LLMGuidance]:
        text = raw.strip()
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            # tolerate trailing commas produced by small models
            fixed = re.sub(r",\s*}", "}", match.group(0))
            try:
                obj = json.loads(fixed)
            except json.JSONDecodeError:
                return None
        rels = obj.get("rels", [])
        if isinstance(rels, str):
            rels = [rels]
        rels = [str(r).strip() for r in rels if str(r).strip()][:5]
        if not rels:
            return None
        atype = str(obj.get("type", "other")).strip().lower()
        if atype not in {"person", "place", "date", "number", "organization", "other"}:
            atype = "other"
        try:
            hops = int(obj.get("hops", 1))
        except (TypeError, ValueError):
            hops = 1
        hops = 1 if hops <= 1 else 2
        return LLMGuidance(rels=rels, answer_type=atype, hops=hops, source="llm", raw=text)

    def guide(self, qid: str, question: str, use_cache: bool = True) -> LLMGuidance:
        if use_cache and qid in self.cache:
            return self.cache[qid]
        started = time.time()
        for _ in range(2):
            try:
                payload = {
                    "model": self.model,
                    "prompt": PROMPT_TEMPLATE.format(question=question),
                    "stream": False,
                    "think": False,
                    "options": {"num_predict": 160, "temperature": 0.1, "num_ctx": 2048},
                }
                resp = requests.post(f"{self.host}/api/generate", json=payload, timeout=self.timeout)
                if resp.status_code != 200:
                    time.sleep(1.0)
                    continue
                parsed = self._parse(resp.json().get("response", ""))
                if parsed is not None:
                    parsed.latency = round(time.time() - started, 2)
                    self._append_cache(qid, parsed)
                    return parsed
            except requests.RequestException:
                time.sleep(1.0)
        fallback = rule_based_guidance(question)
        fallback.latency = round(time.time() - started, 2)
        return fallback


def rule_based_guidance(question: str) -> LLMGuidance:
    """Deterministic offline fallback mirroring the LLM output schema."""
    q = question.lower()
    if re.search(r"\b(when|what year|what date|which year|how old|born|died|founded|established|released)\b", q):
        atype = "date"
    elif re.search(r"\b(who|whom|whose)\b", q):
        atype = "person"
    elif re.search(r"\b(where|which country|which city|what country|what city)\b", q):
        atype = "place"
    elif re.search(r"\b(how many|how much|number of|population)\b", q):
        atype = "number"
    elif re.search(r"\b(what organization|which company|what company)\b", q):
        atype = "organization"
    else:
        atype = "other"
    hops = 2 if re.search(r"\b(of the|of his|of her|of its|who plays|that|which)\b.*\b(who|that|which)\b", q) else 1
    # Relation-phrase hypotheses are simply the content words of the question;
    # the downstream scorer maps them onto relation names.
    rels = [w for w in re.findall(r"[a-z0-9]+", q) if len(w) > 2][:5]
    return LLMGuidance(rels=rels, answer_type=atype, hops=hops, source="rule")
