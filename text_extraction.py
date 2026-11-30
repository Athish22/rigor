"""
RIGOR text mode - Stage 1: unstructured text -> evidence-grounded pseudo-schema
===============================================================================

Pipeline:
  1. Ingest documents (reuses app.load_text_documents: .txt/.md/.docx/.pdf/...)
  2. Sentence-aware chunking with stable chunk ids  ("<doc>#chunk<N>")
  3. Extractor-LLM per chunk: concepts, attributes (+units), relations (+cardinalities),
     is_a links, class-level values/links, multilingual labels and instances, each with a
     verbatim evidence quote; then a recall pass that asks only for what is still missing
  4. Deterministic grounding: an item survives only if its evidence quote is
     found in its chunk (exact or fuzzy partial match >= GROUNDING_THRESHOLD)
  5. Consolidation: name normalisation + fuzzy/embedding merge of duplicates
  6. Emit:
       pseudo_schema.json  same format as sql_schema/*.json, plus a "_meta" block
                           (concept = table, attribute = column, relation = FK with
                           "predicate", is_a + definitions + evidence in _meta)
       extraction.json     chunks, grounded instances, rejected items log

Both outputs are cached and human-editable; later stages read them from disk.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from thefuzz import fuzz

from app import (
    SCHEMA_META_KEY,
    OpenRouterLLM,
    embed_texts,
    load_text_documents,
    to_class_name,
)

GROUNDING_THRESHOLD = 90       # thefuzz partial_ratio for evidence quotes
NAME_FUZZ_THRESHOLD = 92       # fuzzy name match for merging concept names
EMBED_MERGE_THRESHOLD = 0.88   # cosine similarity for merging concept names
MAX_KNOWN_CONCEPTS_IN_PROMPT = 80

# Extractor value_type -> SQL-like type understood by app.SQL_TO_XSD
VALUE_TYPE_TO_SQL = {
    "string": "TEXT", "text": "TEXT", "str": "TEXT",
    "integer": "INTEGER", "int": "INTEGER", "count": "INTEGER",
    "decimal": "DECIMAL", "float": "DOUBLE", "double": "DOUBLE", "number": "DECIMAL", "numeric": "DECIMAL",
    "boolean": "BOOLEAN", "bool": "BOOLEAN",
    "date": "DATE", "datetime": "DATETIME", "timestamp": "DATETIME", "time": "TIME",
    "year": "YEAR", "gyear": "YEAR", "uri": "URI", "url": "URI",
}

EXTRACTOR_SYSTEM = (
    "You are an ontology engineer extracting a domain model from text. "
    "Return only one JSON object, no prose, no code fences."
)


# =========================================================
# CHUNKING
# =========================================================

@dataclass
class Chunk:
    id: str
    doc: str
    text: str


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n\s*\n|\n(?=\s*[-*•\d]+[.)]?\s)")
_ABBREV_END = re.compile(
    r"(?:\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|No|Nr|Fig|Vol|vs|etc|ca|approx|Dipl|Ing|Univ)\.|\b(?:e\.g|i\.e|z\.B|u\.a|d\.h)\.|\b[A-Z]\.)$"
)


def split_sentences(text: str) -> List[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text or "") if p and p.strip()]
    merged: List[str] = []
    for p in parts:
        if merged and _ABBREV_END.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {p}"  # "Dr." / "e.g." / initials do not end a sentence
        else:
            merged.append(p)
    return merged


def chunk_text_by_sentence(text: str, max_chars: int = 1500, overlap_sentences: int = 1) -> List[str]:
    """Group whole sentences into chunks of at most ~max_chars, overlapping by N sentences."""
    sents = split_sentences(text)
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for s in sents:
        if cur and cur_len + len(s) + 1 > max_chars:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences else []
            cur_len = sum(len(x) + 1 for x in cur)
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def build_chunks(docs: Dict[str, str], max_chars: int = 1500) -> List[Chunk]:
    out: List[Chunk] = []
    for doc_name in sorted(docs):
        for i, text in enumerate(chunk_text_by_sentence(docs[doc_name], max_chars=max_chars)):
            out.append(Chunk(id=f"{doc_name}#chunk{i}", doc=doc_name, text=text))
    return out


# =========================================================
# NAME NORMALISATION
# =========================================================

def name_key(name: str) -> str:
    """Comparison key: split camelCase, lowercase, alnum words, naive singular."""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name or ""))
    words = re.findall(r"[a-z0-9]+", s.lower())
    if words:
        w = words[-1]
        if len(w) > 4 and w.endswith("ies"):
            words[-1] = w[:-3] + "y"
        elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            words[-1] = w[:-1]
    return " ".join(words)


def to_predicate_name(name: str) -> str:
    """'is treated by' / 'treated_by' -> 'isTreatedBy' (lowerCamelCase)."""
    words = re.findall(r"[A-Za-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name or "")))
    if not words:
        return "relatedTo"
    first, rest = words[0].lower(), [w[:1].upper() + w[1:].lower() for w in words[1:]]
    return first + "".join(rest)


def to_attribute_name(name: str) -> str:
    return to_predicate_name(name)


# =========================================================
# EXTRACTOR LLM
# =========================================================

def build_extractor_prompt(chunk: Chunk, known_concepts: Sequence[str]) -> str:
    known = ", ".join(list(known_concepts)[:MAX_KNOWN_CONCEPTS_IN_PROMPT]) or "none yet"
    return f"""Extract a COMPLETE domain model (for an OWL ontology) and ALL concrete facts from the TEXT below.

[CONCEPTS ALREADY EXTRACTED FROM EARLIER PARTS OF THE CORPUS]
{known}
Reuse these exact names when the text refers to the same concept. Do not create synonyms of them.

{EXTRACTION_RULES}

[TEXT] (chunk id: {chunk.id})
{chunk.text}
"""


EXTRACTION_RULES = """[RULES]
- Concepts are general categories/types (e.g. Patient, Surgery, Country, CarManufacturer), named in English, singular, PascalCase.
  Every type of a named instance must also be a concept.
- Attributes are literal-valued properties of a concept (e.g. Patient.birthDate). value_type is one of:
  string, integer, decimal, boolean, date, datetime, time, year.
  If the text gives a unit, put it in "unit" (e.g. "mm", "cm", "inch") and do not put the unit in the value.
- Relations link two concepts (subject predicate object); predicate is a lowerCamelCase verb phrase (e.g. undergoes, isTreatedBy).
  Use a relation, not an attribute, when the value is itself a concept or a named thing.
  If the text gives a count ("has four wheels"), set "min" and "max" (both 4). Use "min": 1 when every subject must have one.
- is_a: child concept is a subtype of parent concept whenever the text states it ("A passenger car is a vehicle").
- Instances are specific named individuals/things in the text (a particular person, company, country, product),
  with their type (a concept name), attribute values and relations to other instances.
- class_values: a literal value that holds for EVERY member of a concept (e.g. "The Beetle is 4278 mm long" ->
  concept VolkswagenBeetle, attribute length, value "4278", unit "mm"). Also use it for production periods, default numbers, etc.
- class_links: a link from EVERY member of a concept to one named instance (e.g. "made by Volkswagen" ->
  concept VolkswagenBeetle, predicate isMadeBy, object Volkswagen, object_type CarManufacturer).
  For defaults and options use distinct predicates (e.g. hasDefaultColor / hasAvailableColor).
- labels: names of a concept or instance as written in the text, with an ISO 639-1 language code and a kind:
  "official" (official/formal name), "alternative" (other names, nicknames, translations), "abbreviation" (e.g. VW).
- Definitions that describe parts or mechanisms ("an engine in which a piston in a cylinder is moved by pressure")
  must ALSO be modelled as concepts and relations (Piston, Cylinder, Pressure, hasPiston, isLocatedIn, isMovedBy),
  not only written into a definition.
- Facts are never too obvious to extract: abbreviations, places, dates, family relations between people,
  and actions done by people (e.g. painted, drives) all count.
- required=true only if the text says every instance must have it.
- EVERY item (and every label) needs "evidence": a short quote copied VERBATIM from the TEXT (original language,
  exact characters) that supports the item. Items without verbatim evidence will be discarded.
- Extract only what this TEXT supports. Do not add background knowledge.
- If the text is not in English, keep evidence and labels in the original language but name concepts/properties in English.

[CHECKLIST - go through the TEXT sentence by sentence before answering]
Make sure every sentence is covered by at least one item. Check in particular:
named people, organisations, companies, places and countries; official names, alternative names, translations,
abbreviations; dates, years and periods; numbers with units; counts; parts and mechanisms; defaults and options;
relations between people; who did what to which thing.

[OUTPUT JSON SCHEMA]
{
  "concepts":     [{"name": "", "definition": "", "labels": [{"text": "", "lang": "en", "kind": "alternative"}], "evidence": ""}],
  "attributes":   [{"concept": "", "name": "", "value_type": "string", "unit": "", "required": false, "evidence": ""}],
  "relations":    [{"subject": "", "predicate": "", "object": "", "required": false, "min": null, "max": null, "evidence": ""}],
  "is_a":         [{"child": "", "parent": "", "evidence": ""}],
  "class_values": [{"concept": "", "attribute": "", "value": "", "value_type": "integer", "unit": "", "evidence": ""}],
  "class_links":  [{"concept": "", "predicate": "", "object": "<instance name>", "object_type": "", "evidence": ""}],
  "instances":    [{"name": "", "type": "", "labels": [{"text": "", "lang": "en", "kind": "abbreviation"}],
                    "attributes": {"<attributeName>": "<value>"},
                    "relations": [{"predicate": "", "object": "<instance name>"}], "evidence": ""}]
}"""

LIST_KINDS = ("concepts", "attributes", "relations", "is_a", "class_values", "class_links", "instances")


def build_recall_prompt(chunk: Chunk, first_pass: Dict[str, Any]) -> str:
    """Second pass: show the first extraction and ask only for what is still missing."""
    return f"""Below is a TEXT and a first EXTRACTION from it. The extraction is incomplete.
Find every fact in the TEXT that the EXTRACTION does not yet capture, and return ONLY those new items
(same JSON schema; reuse the existing concept, property and instance names where they fit).
Go through the TEXT sentence by sentence. If nothing is missing, return all lists empty.

{EXTRACTION_RULES}

[EXTRACTION SO FAR]
{json.dumps(first_pass, ensure_ascii=False)}

[TEXT] (chunk id: {chunk.id})
{chunk.text}
"""


def merge_extractions(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: list(a.get(k) or []) for k in LIST_KINDS}
    for k in LIST_KINDS:
        seen = {json.dumps(x, sort_keys=True, ensure_ascii=False) for x in out[k]}
        for item in b.get(k) or []:
            key = json.dumps(item, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                out[k].append(item)
    return out


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I | re.M)
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(t[start:end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


PROMPT_VERSION = 2  # bump when the extraction prompt/schema changes, so old caches are not reused


class ExtractorLLM:
    def __init__(self, client: OpenRouterLLM, cache_dir: Path, recall_pass: bool = True):
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.recall_pass = recall_pass

    def _cache_path(self, chunk: Chunk) -> Path:
        return self.cache_dir / (re.sub(r"[^A-Za-z0-9_.-]", "_", chunk.id) + ".json")

    def _call(self, prompt: str, tag: str) -> Dict[str, Any]:
        result: Optional[Dict[str, Any]] = None
        for _ in range(2):
            raw = self.client.generate(prompt, temperature=0.1, max_tokens=12000, system=EXTRACTOR_SYSTEM, tag=tag)
            result = parse_json_object(raw)
            if result is not None:
                break
            prompt += "\n\nYour previous answer was not valid JSON. Return only the JSON object."
        return result or {}

    def extract(self, chunk: Chunk, known_concepts: Sequence[str]) -> Dict[str, Any]:
        cache = self._cache_path(chunk)
        if cache.exists():
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if (cached.get("chunk_text") == chunk.text and cached.get("prompt_version") == PROMPT_VERSION
                    and cached.get("recall_pass") == self.recall_pass):
                return cached["result"]

        result = self._call(build_extractor_prompt(chunk, known_concepts), "extractor")
        record: Dict[str, Any] = {"chunk_text": chunk.text, "prompt_version": PROMPT_VERSION,
                                  "recall_pass": self.recall_pass, "first_pass": result}
        if self.recall_pass:
            extra = self._call(build_recall_prompt(chunk, result), "extractor-recall")
            record["recall_additions"] = extra
            result = merge_extractions(result, extra)
        record["result"] = result
        cache.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return result


# =========================================================
# DETERMINISTIC GROUNDING
# =========================================================

def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def is_grounded(evidence: str, chunk_text: str, threshold: int = GROUNDING_THRESHOLD) -> bool:
    ev, txt = _norm_ws(evidence), _norm_ws(chunk_text)
    if len(ev) < 3:
        return False
    if ev in txt:
        return True
    return fuzz.partial_ratio(ev, txt) >= threshold


# =========================================================
# CONSOLIDATION
# =========================================================

class _UnionFind:
    def __init__(self, items: Sequence[str]):
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_names(surface_counts: Dict[str, int], use_embeddings: bool = True) -> Dict[str, str]:
    """
    Map every surface concept name -> canonical PascalCase class name.
    Merge by identical name_key, fuzzy name ratio, and (optionally) embedding cosine.
    Canonical form = most frequent surface name in the cluster.
    """
    names = sorted(surface_counts)
    if not names:
        return {}
    uf = _UnionFind(names)

    by_key: Dict[str, List[str]] = defaultdict(list)
    for n in names:
        by_key[name_key(n)].append(n)
    for group in by_key.values():
        for other in group[1:]:
            uf.union(group[0], other)

    keys = sorted(by_key)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if fuzz.ratio(a, b) >= NAME_FUZZ_THRESHOLD:
                uf.union(by_key[a][0], by_key[b][0])

    if use_embeddings and len(keys) > 1:
        vecs = embed_texts(keys)
        sims = vecs @ vecs.T
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                if sims[i, j] >= EMBED_MERGE_THRESHOLD:
                    uf.union(by_key[keys[i]][0], by_key[keys[j]][0])

    clusters: Dict[str, List[str]] = defaultdict(list)
    for n in names:
        clusters[uf.find(n)].append(n)

    mapping: Dict[str, str] = {}
    for members in clusters.values():
        best = max(members, key=lambda m: (surface_counts[m], -len(m), m))
        canonical = to_class_name(re.sub(r"[^A-Za-z0-9 _-]", " ", best)) or "Thing"
        for m in members:
            mapping[m] = canonical
    return mapping


def _breaks_dag(edges: Dict[str, set], child: str, parent: str) -> bool:
    """True if adding child->parent would create a cycle (parent already reaches child)."""
    stack, seen = [parent], set()
    while stack:
        n = stack.pop()
        if n == child:
            return True
        if n in seen:
            continue
        seen.add(n)
        stack.extend(edges.get(n, ()))
    return False


def _label_list(labels: Any, chunk_text_: str, cid: str) -> List[Dict[str, Any]]:
    """Keep only labels whose text literally occurs in the chunk (short names like 'VW' included)."""
    out: List[Dict[str, Any]] = []
    if not isinstance(labels, list):
        return out
    txt = _norm_ws(chunk_text_)
    for lab in labels:
        if not isinstance(lab, dict):
            continue
        text = re.sub(r"\s+", " ", str(lab.get("text") or "")).strip()
        if not text or _norm_ws(text) not in txt:
            continue
        kind = str(lab.get("kind") or "alternative").strip().lower()
        kind = kind if kind in {"official", "alternative", "abbreviation"} else "alternative"
        lang = re.sub(r"[^A-Za-z-]", "", str(lab.get("lang") or "")).lower() or None
        out.append({"text": text, "lang": lang, "kind": kind, "chunk": cid})
    return out


def _merge_labels(target: List[Dict[str, Any]], new: List[Dict[str, Any]]) -> None:
    seen = {(l["text"], l["lang"], l["kind"]) for l in target}
    for l in new:
        if (l["text"], l["lang"], l["kind"]) not in seen:
            seen.add((l["text"], l["lang"], l["kind"]))
            target.append(l)


def _as_count(v: Any) -> Optional[int]:
    try:
        n = int(str(v).strip())
        return n if n >= 0 else None
    except (TypeError, ValueError):
        return None


def consolidate(
    chunks: Sequence[Chunk],
    per_chunk: Dict[str, Dict[str, Any]],
    min_support: int = 1,
    use_embeddings: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Grounding + merging. Returns (pseudo_schema_json, extraction_json)."""
    chunk_text = {c.id: c.text for c in chunks}
    rejected: List[Dict[str, Any]] = []
    grounded: Dict[str, List[Dict[str, Any]]] = defaultdict(list)  # kind -> items with chunk id

    def keep(kind: str, item: Dict[str, Any], cid: str, required_fields: Sequence[str]) -> None:
        if not isinstance(item, dict):
            return
        missing = [f for f in required_fields if not str(item.get(f) or "").strip()]
        if missing:
            rejected.append({"kind": kind, "chunk": cid, "item": item, "reason": f"missing {missing}"})
            return
        if not is_grounded(item.get("evidence", ""), chunk_text[cid]):
            rejected.append({"kind": kind, "chunk": cid, "item": item, "reason": "evidence not found in chunk"})
            return
        grounded[kind].append({**item, "_chunk": cid, "_labels": _label_list(item.get("labels"), chunk_text[cid], cid)})

    required_by_kind = {
        "concepts": ["name"], "attributes": ["concept", "name"], "relations": ["subject", "predicate", "object"],
        "is_a": ["child", "parent"], "class_values": ["concept", "attribute", "value"],
        "class_links": ["concept", "predicate", "object", "object_type"], "instances": ["name", "type"],
    }
    for c in chunks:
        res = per_chunk.get(c.id) or {}
        for kind, req in required_by_kind.items():
            for it in res.get(kind) or []:
                keep(kind, it, c.id, req)

    # Every concept name mentioned anywhere (grounded) is a candidate class.
    surface_counts: Dict[str, int] = defaultdict(int)
    for it in grounded["concepts"]:
        surface_counts[it["name"].strip()] += 1
    concept_fields = {"attributes": ["concept"], "relations": ["subject", "object"], "is_a": ["child", "parent"],
                      "class_values": ["concept"], "class_links": ["concept", "object_type"], "instances": ["type"]}
    for kind, fields in concept_fields.items():
        for it in grounded[kind]:
            for f in fields:
                surface_counts[str(it[f]).strip()] += 0
    canon = cluster_names(surface_counts, use_embeddings=use_embeddings)

    concepts: Dict[str, Dict[str, Any]] = {}

    def concept(name: str) -> Dict[str, Any]:
        c = canon[str(name).strip()]
        if c not in concepts:
            concepts[c] = {"definition": "", "evidence": [], "chunks": [], "aliases": [], "labels": [], "support": 0}
        return concepts[c]

    def add_ev(rec: Dict[str, Any], it: Dict[str, Any]) -> None:
        ev = str(it.get("evidence", "")).strip()
        if ev and ev not in rec["evidence"]:
            rec["evidence"].append(ev)
        if it["_chunk"] not in rec["chunks"]:
            rec["chunks"].append(it["_chunk"])

    for it in grounded["concepts"]:
        rec = concept(it["name"])
        add_ev(rec, it)
        _merge_labels(rec["labels"], it["_labels"])
        if not rec["definition"] and str(it.get("definition", "")).strip():
            rec["definition"] = str(it["definition"]).strip()
        alias = it["name"].strip()
        if alias != canon[alias] and alias not in rec["aliases"]:
            rec["aliases"].append(alias)
    for kind, fields in concept_fields.items():
        for it in grounded[kind]:
            for f in fields:
                rec = concept(it[f])
                if it["_chunk"] not in rec["chunks"]:
                    rec["chunks"].append(it["_chunk"])
                if kind != "instances" and not rec["evidence"]:
                    add_ev(rec, it)
    for rec in concepts.values():
        rec["support"] = len(rec["chunks"])

    kept = {c for c, rec in concepts.items() if rec["support"] >= min_support}
    for c in sorted(set(concepts) - kept):
        rejected.append({"kind": "concepts", "item": {"name": c}, "reason": f"support < {min_support}"})

    # Attributes (class_values imply an attribute too)
    attributes: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    def add_attribute(c: str, name: str, value_type: Any, unit: Any, required: bool, it: Dict[str, Any]) -> str:
        a = to_attribute_name(name)
        vt = VALUE_TYPE_TO_SQL.get(str(value_type or "string").strip().lower(), "TEXT")
        rec = attributes[c].setdefault(a, {"type": vt, "required": False, "unit": "", "evidence": [], "chunks": []})
        rec["required"] = rec["required"] or required
        if not rec["unit"] and str(unit or "").strip():
            rec["unit"] = str(unit).strip()
        add_ev(rec, it)
        return a

    for it in grounded["attributes"]:
        c = canon[it["concept"].strip()]
        if c in kept:
            add_attribute(c, it["name"], it.get("value_type"), it.get("unit"), bool(it.get("required")), it)

    class_values: List[Dict[str, Any]] = []
    for it in grounded["class_values"]:
        c = canon[it["concept"].strip()]
        if c not in kept:
            continue
        a = add_attribute(c, it["attribute"], it.get("value_type"), it.get("unit"), False, it)
        class_values.append({"concept": c, "attribute": a, "value": str(it["value"]).strip(),
                             "unit": str(it.get("unit") or "").strip(),
                             "evidence": it.get("evidence", ""), "chunks": [it["_chunk"]]})

    # Relations (dedupe on subject, predicate, object); class_links imply a relation too
    relations: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    def add_relation(s: str, pred: str, o: str, it: Dict[str, Any]) -> Tuple[str, str, str]:
        p = to_predicate_name(pred)
        rec = relations.setdefault((s, p, o), {"required": False, "min": None, "max": None, "evidence": [], "chunks": []})
        rec["required"] = rec["required"] or bool(it.get("required"))
        for bound in ("min", "max"):
            n = _as_count(it.get(bound))
            if n is not None and rec[bound] is None:
                rec[bound] = n
        add_ev(rec, it)
        return (s, p, o)

    for it in grounded["relations"]:
        s, o = canon[it["subject"].strip()], canon[it["object"].strip()]
        if s in kept and o in kept:
            add_relation(s, it["predicate"], o, it)

    class_links_raw: List[Tuple[Tuple[str, str, str], Dict[str, Any]]] = []
    for it in grounded["class_links"]:
        s, o = canon[it["concept"].strip()], canon[it["object_type"].strip()]
        if s in kept and o in kept:
            class_links_raw.append((add_relation(s, it["predicate"], o, {**it, "required": False}), it))

    # is_a (DAG only, no self loops)
    is_a_edges: Dict[str, set] = defaultdict(set)
    is_a: List[Dict[str, Any]] = []
    for it in grounded["is_a"]:
        ch, pa = canon[it["child"].strip()], canon[it["parent"].strip()]
        if ch == pa or ch not in kept or pa not in kept or pa in is_a_edges[ch]:
            continue
        if _breaks_dag(is_a_edges, ch, pa):
            rejected.append({"kind": "is_a", "chunk": it["_chunk"], "item": it, "reason": "would create a subclass cycle"})
            continue
        is_a_edges[ch].add(pa)
        is_a.append({"child": ch, "parent": pa, "evidence": it.get("evidence", ""), "chunks": [it["_chunk"]]})

    # ---- pseudo-schema in sql_schema/*.json format ----
    schema_json: Dict[str, Any] = {}
    rel_meta: Dict[str, Any] = {}
    rel_col: Dict[Tuple[str, str, str], str] = {}
    for c in sorted(kept):
        cols: Dict[str, Any] = {}
        fks: List[Dict[str, Any]] = []
        for a, rec in sorted(attributes.get(c, {}).items()):
            cols[a] = {"type": rec["type"], "raw_type": rec["type"], "nullable": not rec["required"],
                       "primary_key": False, "unique": False, "default": None}
        for (s, p, o), rec in sorted(relations.items()):
            if s != c:
                continue
            col = p if p not in cols else f"{p}{o}"
            cols[col] = {"type": "RELATION", "raw_type": f"RELATION -> {o}", "nullable": not rec["required"],
                         "primary_key": False, "unique": False, "default": None}
            fks.append({"column": col, "references_table": o, "references_column": "id", "predicate": col})
            rel_meta[f"{s}.{col}"] = {"object": o, **rec}
            rel_col[(s, p, o)] = col
        schema_json[c] = {"columns": cols, "foreign_keys": fks}

    class_links: List[Dict[str, Any]] = []
    for key, it in class_links_raw:
        class_links.append({"concept": key[0], "property": rel_col[key], "object": str(it["object"]).strip(),
                            "object_type": key[2], "evidence": it.get("evidence", ""), "chunks": [it["_chunk"]]})

    schema_json[SCHEMA_META_KEY] = {
        "source": "text",
        "concepts": {c: concepts[c] for c in sorted(kept)},
        "attributes": {f"{c}.{a}": {k: v for k, v in rec.items() if k in ("evidence", "chunks", "unit")}
                       for c, attrs in attributes.items() for a, rec in attrs.items()},
        "relations": rel_meta,
        "is_a": is_a,
        "class_values": class_values,
        "class_links": class_links,
    }

    # ---- instances (for KG) ----
    instances: List[Dict[str, Any]] = []
    for it in grounded["instances"]:
        t = canon[it["type"].strip()]
        if t not in kept:
            continue
        attrs = it.get("attributes") if isinstance(it.get("attributes"), dict) else {}
        rels = it.get("relations") if isinstance(it.get("relations"), list) else []
        instances.append({
            "name": str(it["name"]).strip(),
            "type": t,
            "labels": it["_labels"],
            "attributes": {to_attribute_name(k): v for k, v in attrs.items() if v not in (None, "")},
            "relations": [
                {"predicate": to_predicate_name(r.get("predicate", "")), "object": str(r.get("object", "")).strip()}
                for r in rels if isinstance(r, dict) and r.get("object")
            ],
            "evidence": it.get("evidence", ""),
            "chunk": it["_chunk"],
        })
    # Objects of class_links are named individuals too.
    known_instances = {name_key(i["name"]) for i in instances}
    for link, (_, it) in zip(class_links, class_links_raw):
        if name_key(link["object"]) not in known_instances:
            known_instances.add(name_key(link["object"]))
            instances.append({"name": link["object"], "type": link["object_type"], "labels": [], "attributes": {},
                              "relations": [], "evidence": link["evidence"], "chunk": it["_chunk"]})

    extraction_json = {
        "chunks": {c.id: c.text for c in chunks},
        "instances": instances,
        "rejected": rejected,
        "stats": {
            "chunks": len(chunks),
            "concepts": len(kept),
            "attributes": sum(len(v) for v in attributes.values()),
            "relations": len(relations),
            "is_a": len(is_a),
            "class_values": len(class_values),
            "class_links": len(class_links),
            "labels": sum(len(concepts[c]["labels"]) for c in kept) + sum(len(i["labels"]) for i in instances),
            "instances": len(instances),
            "rejected": len(rejected),
        },
    }
    return schema_json, extraction_json


# =========================================================
# ENTRY POINT
# =========================================================

def run_extraction(
    corpus_path: Path | str,
    out_dir: Path | str,
    client: Optional[OpenRouterLLM],
    max_chars: int = 1500,
    min_support: int = 1,
    use_embeddings: bool = True,
    recall_pass: bool = True,
) -> Tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n[Extract] Loading corpus...")
    docs = load_text_documents(corpus_path)
    if not docs:
        raise RuntimeError(f"No readable documents in {corpus_path}")
    chunks = build_chunks(docs, max_chars=max_chars)
    print(f"[Extract] {len(docs)} documents -> {len(chunks)} chunks")

    extractor = ExtractorLLM(client, out_dir / "raw_extractions", recall_pass=recall_pass) if client else None
    if extractor is None:
        print("[Extract] No LLM client: using cached raw extractions only")

    per_chunk: Dict[str, Dict[str, Any]] = {}
    known: List[str] = []
    for i, ch in enumerate(chunks, 1):
        if extractor is None:
            cache = out_dir / "raw_extractions" / (re.sub(r"[^A-Za-z0-9_.-]", "_", ch.id) + ".json")
            res = json.loads(cache.read_text(encoding="utf-8"))["result"] if cache.exists() else {}
        else:
            print(f"[Extract] {i}/{len(chunks)} {ch.id}")
            res = extractor.extract(ch, known)
        per_chunk[ch.id] = res
        for c in res.get("concepts") or []:
            n = str((c or {}).get("name", "")).strip() if isinstance(c, dict) else ""
            if n and n not in known:
                known.append(n)

    print("[Extract] Grounding and consolidating...")
    schema_json, extraction_json = consolidate(chunks, per_chunk, min_support=min_support, use_embeddings=use_embeddings)

    schema_path = out_dir / "pseudo_schema.json"
    extraction_path = out_dir / "extraction.json"
    schema_path.write_text(json.dumps(schema_json, ensure_ascii=False, indent=2), encoding="utf-8")
    extraction_path.write_text(json.dumps(extraction_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Extract] Stats: {extraction_json['stats']}")
    print(f"[Extract] -> {schema_path}\n[Extract] -> {extraction_path}")
    return schema_path, extraction_path
