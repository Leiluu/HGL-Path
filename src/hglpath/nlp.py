"""Lightweight text utilities shared by the HGL-Path framework.

The framework deliberately avoids heavy NLP dependencies: tokenisation, a
crude suffix stemmer and a small domain synonym table are enough for the
relation-prior scoring used in the paper.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Set

STOPWORDS: Set[str] = set(
    """a an the of in on at to for from by with about as is are was were be been being
    do does did what which who whom whose when where why how many much can could will
    would should may might have has had i my me you your he she it its they them their
    this that these those there here if then than so such not no nor but or and also very
    more most some any each every other into out up down over under again further once
    s t just don should now""".split()
)

# Domain synonyms used to bridge the lexical gap between questions and
# Freebase-style relation names.  These expansions apply to *question tokens*.
SYNONYMS = {
    "born": "birth", "birth": "born", "die": "death", "died": "death", "dead": "death",
    "death": "died", "deceased": "death", "marry": "marriage", "married": "marriage",
    "wife": "spouse", "husband": "spouse", "spouse": "married", "kid": "child",
    "kids": "children", "child": "children", "children": "kid", "dad": "father",
    "mom": "mother", "father": "parent", "mother": "parent", "parents": "parent",
    "play": "starring", "played": "starring", "star": "starring", "stars": "starring",
    "actor": "starring", "actress": "starring", "character": "film", "role": "film",
    "direct": "director", "directed": "director", "director": "directed",
    "write": "written", "written": "writer", "wrote": "written", "author": "written",
    "writer": "written", "speak": "language", "spoken": "language", "language": "languages",
    "languages": "speak", "talk": "language", "live": "lived", "lived": "location",
    "lives": "lived", "reside": "lived", "residence": "lived", "from": "location",
    "where": "place", "place": "location", "located": "location", "when": "date",
    "year": "date", "date": "year", "old": "birth", "age": "birth", "job": "profession",
    "occupation": "profession", "work": "works", "found": "founder", "founded": "founder",
    "govern": "government", "government": "govern", "part": "containedby",
    "invent": "invention", "invented": "inventions", "movie": "film", "movies": "film",
    "song": "music", "album": "album", "band": "band", "music": "music",
    "religion": "religion", "religious": "religion", "party": "party",
}


def normalize_text(text: str) -> str:
    """Lower-case, strip and collapse whitespace."""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def normalize_entity(text: str) -> str:
    """Normalisation used for entity/answer matching (keeps punctuation-light)."""
    return normalize_text(text).replace("_", " ")


def _stem(word: str) -> str:
    for suffix in ("ations", "ation", "ings", "ing", "ers", "er", "ies", "ied", "ed", "es", "s"):
        if len(word) > 4 and word.endswith(suffix):
            base = word[: -len(suffix)]
            return base + "y" if suffix == "ies" else base
    return word


def content_tokens(text: str, expand_synonyms: bool = True) -> Set[str]:
    """Return stemmed content tokens of a question."""
    out: Set[str] = set()
    for word in re.findall(r"[a-z0-9]+", normalize_text(text)):
        if word in STOPWORDS:
            continue
        stem = _stem(word)
        out.add(stem)
        if expand_synonyms:
            for key in (word, stem):
                if key in SYNONYMS:
                    out.add(_stem(SYNONYMS[key]))
    return out


def relation_tokens(relation: str) -> Set[str]:
    """Verbalise a Freebase relation name into stemmed tokens.

    ``people.person.place_of_birth`` -> {person, place, birth}.  The leading
    domain segment (``people``) is dropped, matching how relation names are
    usually verbalised in Freebase QA.
    """
    parts = relation.split(".")
    segment = " ".join(parts[1:]) if len(parts) > 1 and parts[0] in {
        "people", "film", "location", "government", "organization", "music", "book",
        "sports", "soccer", "base", "common", "business", "tv", "theatre", "award",
        "travel", "education", "medicine", "aviation", "military", "visual_art",
        "protected_sites", "fictional_universe", "influence", "law", "geography",
        "celebrities", "internet", "user", "freebase", "meteorology", "olympics",
        "architecture", "royalty", "astronomy", "biology", "chemistry", "food",
        "measured_unit", "language", "religion", "cvg", "exhibitions", "conferences",
        "projects", "interests", "media_common", "symbols", "type", "kg", "comic",
        "games", "broadcast", "library", "boats", "automotive", "rail", "space",
    } else relation
    words = re.findall(r"[a-z0-9]+", segment.lower().replace("_", " "))
    tokens = {_stem(w) for w in words if w not in STOPWORDS and w not in {"type", "topic", "thing"}}
    return tokens or {_stem(w) for w in words}


def is_mid(text: str) -> bool:
    """True for Freebase machine identifiers (``m.0abc``, ``g.1xyz``) or ``/m/`` ids."""
    return bool(re.fullmatch(r"(?:m\.|g\.|/m/)[0-9a-z_]+", text.strip().lower()))


def is_number_like(text: str) -> bool:
    return bool(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text.strip()))


def is_year_like(text: str) -> bool:
    return bool(re.fullmatch(r"\d{4}(?:-\d{2}(?:-\d{2})?)?", text.strip()))


def surface_type(text: str) -> str:
    """Coarse answer-type classifier from surface form only."""
    t = normalize_text(text)
    if is_year_like(t):
        return "date"
    if is_number_like(t) or re.fullmatch(r"\d+\.\d+ (?:million|billion|km|m|mi)", t):
        return "number"
    if re.fullmatch(r".*\b(country|united states|states|city|town|county|province|republic)\b.*", t):
        return "place"
    if re.fullmatch(r".*\b(inc\.?|company|corporation|university|college|institute|association|party|organization)\b.*", t):
        return "organization"
    return "other"


def token_overlap(a: Iterable[str], b: Iterable[str]) -> float:
    """Jaccard-style containment between two token sets."""
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / (len(sa) ** 0.5 * len(sb) ** 0.5)
