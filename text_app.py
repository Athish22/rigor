"""
RIGOR text mode - Stage 2: pseudo-schema -> enriched OWL ontology
=================================================================

Reuses the RIGOR loop in app.run_semantic_enrichment() with text-specific pieces:
  * text_direct_mapping / text_render : deterministic mapping of the pseudo-schema where
    comments come from extracted definitions/evidence, prov:wasDerivedFrom points at the
    source text chunks, and is_a links become rdfs:subClassOf
  * text_traversal : FK-style ordering where relation targets AND is_a parents come first
  * TextJudgeLLM   : reviews each concept's fragment against its evidence and returns
    APPROVED / APPROVED_WITH_CORRECTIONS / REJECTED (default: Judge-only mode)
  * TextOntologyLLM: optional Gen-LLM (--gen-llm) for the full Gen + Judge ablation
  * validate_text_grounding : deterministic check that new named classes/properties
    introduced by the LLM are supported by the source text
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote

from rdflib import Graph, Literal, Namespace, OWL, RDF, RDFS, URIRef, XSD
from thefuzz import fuzz

import app
from app import (
    BASE,
    ONTOLOGY_IRI,
    PROV,
    ForeignKey,
    JudgeLLM,
    OntologyLLM,
    Schema,
    Table,
    data_property_name,
    direct_mapping_graph_for_table,
    ensure_namespaces,
    humanize_identifier,
    load_schema_from_json,
    load_schema_meta,
    parse_llm_ontology,
    object_property_name_for_fk,
    to_class_name,
    traverse_schema_fk_order,
    uri,
    xsd_prefixed,
)
from text_extraction import name_key

IS_A_PSEUDO_FK = "__is_a__"
TEXT_GROUNDING_THRESHOLD = 90


def _clean_literal(s: Any, limit: int = 400) -> str:
    """Make text safe inside a Manchester "..." literal (the RIGOR parser stops at the first quote)."""
    s = re.sub(r"\s+", " ", str(s or "")).replace('"', "'").replace("\\", "/").strip()
    return s if len(s) <= limit else s[: limit - 3] + "..."


def chunk_iri(chunk_id: str) -> URIRef:
    return URIRef(f"{ONTOLOGY_IRI}/provenance/text/{quote(chunk_id, safe='')}")


INST = Namespace("http://example.org/instance/")


def instance_iri(class_local: str, name: str) -> URIRef:
    """IRI of a named individual; shared by the ontology (hasValue axioms) and the KG builder."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_") or "unnamed"
    return INST[f"{class_local}/{quote(slug, safe='')}"]


def cast_value(value: Any, xsd_type: URIRef) -> Optional[Literal]:
    """Cast to the declared XSD range; None if the value is not valid for it."""
    v = str(value).strip()
    if not v:
        return None
    if xsd_type == XSD.boolean:
        low = v.lower()
        if low in {"true", "yes", "1", "ja"}:
            return Literal(True)
        if low in {"false", "no", "0", "nein"}:
            return Literal(False)
        return None
    if xsd_type == XSD.gYear:
        m = re.search(r"(?<!\d)-?\d{4}(?!\d)", v)
        return Literal(m.group(0), datatype=XSD.gYear) if m else None
    if xsd_type in (XSD.integer, XSD.decimal, XSD.float, XSD.double):
        m = re.search(r"-?\d+(?:[.,]\d+)?", v)
        if not m:
            return None
        num = m.group(0).replace(",", ".")
        if xsd_type == XSD.integer:
            if "." in num:
                return None
            return Literal(int(num), datatype=XSD.integer)
        return Literal(num, datatype=xsd_type)
    if xsd_type == XSD.dateTime:
        v = v.replace(" ", "T")
    lit = Literal(v, datatype=xsd_type if str(xsd_type).startswith(str(XSD)) else XSD.string)
    return None if getattr(lit, "ill_typed", False) else lit


def manchester_literal(lit: Literal) -> str:
    return f'"{_clean_literal(lit)}"^^{xsd_prefixed(lit.datatype or XSD.string)}'


def label_lines(labels: Sequence[Dict[str, Any]]) -> List[str]:
    """
    Text labels -> SKOS annotations: the first 'official' name per language is skos:prefLabel,
    every other name (alternative, translation, abbreviation) is skos:altLabel.
    """
    out: List[str] = []
    pref_langs: Set[Optional[str]] = set()
    for lab in labels:
        text = _clean_literal(lab.get("text", ""), 200)
        if not text:
            continue
        lang = lab.get("lang")
        tag = f"@{lang}" if lang else ""
        if lab.get("kind") == "official" and lang not in pref_langs:
            pref_langs.add(lang)
            out.append(f'skos:prefLabel "{text}"{tag}')
        else:
            out.append(f'skos:altLabel "{text}"{tag}')
    return out


class TextMode:
    """Holds the pseudo-schema metadata and provides the hooks injected into the RIGOR loop."""

    def __init__(self, schema: Schema, meta: Dict[str, Any], chunks: Dict[str, str]):
        self.schema = schema
        self.meta = meta
        self.chunks = chunks
        self.concepts: Dict[str, Any] = meta.get("concepts", {})
        self.attr_meta: Dict[str, Any] = meta.get("attributes", {})
        self.rel_meta: Dict[str, Any] = meta.get("relations", {})
        self.parents: Dict[str, List[Dict[str, Any]]] = {}
        for e in meta.get("is_a", []):
            if e.get("child") in schema and e.get("parent") in schema:
                self.parents.setdefault(e["child"], []).append(e)
        self.class_values: List[Dict[str, Any]] = [v for v in meta.get("class_values", []) if v.get("concept") in schema]
        self.class_links: List[Dict[str, Any]] = [
            l for l in meta.get("class_links", []) if l.get("concept") in schema and l.get("object_type") in schema
        ]
        self.chunk_texts_lower = [re.sub(r"\s+", " ", t).lower() for t in chunks.values()]
        self.allowed_names = self._deterministic_names()

    # ---------- annotations ----------
    def _class_comment(self, table: str) -> str:
        rec = self.concepts.get(table, {})
        text = rec.get("definition") or f"Concept '{humanize_identifier(table)}' extracted from the source text."
        if rec.get("evidence"):
            text += f" Evidence: '{rec['evidence'][0]}'"
        return _clean_literal(text)

    def _attr_comment(self, table: str, col) -> str:
        rec = self.attr_meta.get(f"{table}.{col.name}", {})
        text = f"Attribute '{humanize_identifier(col.name)}' of {humanize_identifier(table)} extracted from text; datatype {xsd_prefixed(col.xsd_type)}."
        if rec.get("unit"):
            text += f" Unit: {rec['unit']}."
        if rec.get("evidence"):
            text += f" Evidence: '{rec['evidence'][0]}'"
        return _clean_literal(text)

    def _rel_comment(self, table: str, fk: ForeignKey) -> str:
        rec = self.rel_meta.get(f"{table}.{fk.column}", {})
        text = f"Relation: {humanize_identifier(table)} {humanize_identifier(fk.predicate or fk.column).lower()} {humanize_identifier(fk.references_table)}."
        if fk.references_table == table:
            text += " This is an explicit recursive self-referential relationship."
        if rec.get("evidence"):
            text += f" Evidence: '{rec['evidence'][0]}'"
        return _clean_literal(text)

    def _chunks_of(self, rec: Dict[str, Any], fallback: Sequence[str] = ()) -> List[str]:
        return list(rec.get("chunks") or fallback)

    def _attr_label(self, table: str, col_name: str) -> str:
        unit = self.attr_meta.get(f"{table}.{col_name}", {}).get("unit")
        return humanize_identifier(col_name) + (f" ({unit})" if unit else "")

    # ---------- richer axioms: labels, cardinalities, class-level values/links ----------
    def extra_axioms(self, table_name: str, schema: Schema) -> List[str]:
        """
        Manchester lines for what a plain table mapping cannot express:
          * skos:prefLabel / skos:altLabel (official, alternative, translated, abbreviated names)
          * qualified cardinalities from counts in the text  (p exactly 4 Wheel)
          * class-level literal values                        (p value "4278"^^xsd:integer)
          * class-level links to named individuals            (p value <individual>) + Individual declarations
        Used by both render() and direct_mapping(), so the LLM sees exactly what is merged.
        """
        table = schema[table_name]
        cls = to_class_name(table_name)
        lines: List[str] = []
        labels = label_lines(self.concepts.get(table_name, {}).get("labels", []))
        axioms: List[str] = []

        fk_by_col = {fk.column: fk for fk in table.foreign_keys}
        for col_name, fk in fk_by_col.items():
            rec = self.rel_meta.get(f"{table_name}.{col_name}", {})
            lo, hi = rec.get("min"), rec.get("max")
            if lo is None and hi is None or fk.references_table not in schema:
                continue
            prop, rng = object_property_name_for_fk(fk, table_name), to_class_name(fk.references_table)
            if lo is not None and lo == hi:
                axioms.append(f"{prop} exactly {lo} {rng}")
            else:
                if lo is not None:
                    axioms.append(f"{prop} min {lo} {rng}")
                if hi is not None:
                    axioms.append(f"{prop} max {hi} {rng}")

        for v in self.class_values:
            if v["concept"] != table_name or v["attribute"] not in table.columns:
                continue
            col = table.columns[v["attribute"]]
            lit = cast_value(v["value"], col.xsd_type)
            if lit is None:
                print(f"  [text] class value {table_name}.{v['attribute']}={v['value']!r} does not fit {xsd_prefixed(col.xsd_type)}; skipped")
                continue
            axioms.append(f"{data_property_name(table_name, v['attribute'])} value {manchester_literal(lit)}")

        individuals: Dict[URIRef, Tuple[str, str, List[str]]] = {}
        for l in self.class_links:
            if l["concept"] != table_name or l["property"] not in fk_by_col:
                continue
            fk = fk_by_col[l["property"]]
            obj_cls = to_class_name(l["object_type"])
            ind = instance_iri(obj_cls, l["object"])
            axioms.append(f"{object_property_name_for_fk(fk, table_name)} value <{ind}>")
            individuals[ind] = (obj_cls, l["object"], self._chunks_of(l))

        if labels or axioms:
            lines += ["", f"Class: {cls}"]
            if labels:
                lines.append("  Annotations:")
                lines += [f"    {x}" + ("," if i < len(labels) - 1 else "") for i, x in enumerate(labels)]
            lines += [f"  SubClassOf: {a}" for a in axioms]
        for ind, (obj_cls, name, chunk_ids) in individuals.items():
            ann = [f'rdfs:label "{_clean_literal(name, 200)}"@en'] + [f"prov:wasDerivedFrom <{chunk_iri(c)}>" for c in chunk_ids]
            lines += ["", f"Individual: <{ind}>", "  Annotations:"]
            lines += [f"    {x}" + ("," if i < len(ann) - 1 else "") for i, x in enumerate(ann)]
            lines.append(f"  Types: {obj_cls}")
        return lines

    # ---------- deterministic mapping (graph) ----------
    def direct_mapping(self, table_name: str, schema: Schema) -> Graph:
        g = direct_mapping_graph_for_table(table_name, schema)
        table = schema[table_name]
        class_uri = uri(to_class_name(table_name))
        concept_chunks = self._chunks_of(self.concepts.get(table_name, {}))

        def reannotate(subject: URIRef, label: str, comment: str, chunk_ids: Sequence[str]) -> None:
            for p in (RDFS.label, RDFS.comment, PROV.wasDerivedFrom):
                g.remove((subject, p, None))
            g.add((subject, RDFS.label, Literal(label, lang="en")))
            g.add((subject, RDFS.comment, Literal(comment, lang="en")))
            for cid in chunk_ids or [f"{table_name}"]:
                g.add((subject, PROV.wasDerivedFrom, chunk_iri(cid)))

        reannotate(class_uri, humanize_identifier(to_class_name(table_name)), self._class_comment(table_name), concept_chunks)

        fk_by_col = {fk.column: fk for fk in table.foreign_keys}
        for col in table.columns.values():
            if col.name in fk_by_col:
                fk = fk_by_col[col.name]
                if fk.references_table not in schema:
                    continue
                p = uri(object_property_name_for_fk(fk, table_name))
                rec = self.rel_meta.get(f"{table_name}.{col.name}", {})
                reannotate(p, humanize_identifier(fk.predicate or col.name), self._rel_comment(table_name, fk),
                           self._chunks_of(rec, concept_chunks))
            else:
                p = uri(data_property_name(table_name, col.name))
                rec = self.attr_meta.get(f"{table_name}.{col.name}", {})
                reannotate(p, self._attr_label(table_name, col.name), self._attr_comment(table_name, col),
                           self._chunks_of(rec, concept_chunks))

        for e in self.parents.get(table_name, []):
            parent_uri = uri(to_class_name(e["parent"]))
            g.add((parent_uri, RDF.type, OWL.Class))
            g.add((class_uri, RDFS.subClassOf, parent_uri))
        extra = self.extra_axioms(table_name, schema)
        if extra:
            g += parse_llm_ontology("\n".join(extra))
        return g

    # ---------- deterministic mapping (Manchester text shown to the LLMs) ----------
    def render(self, table_name: str, schema: Schema) -> str:
        table = schema[table_name]
        cls = to_class_name(table_name)
        concept_chunks = self._chunks_of(self.concepts.get(table_name, {}))

        def prov_lines(chunk_ids: Sequence[str]) -> List[str]:
            ids = list(chunk_ids) or [table_name]
            return [f"    prov:wasDerivedFrom <{chunk_iri(c)}>" + ("," if i < len(ids) - 1 else "") for i, c in enumerate(ids)]

        lines = [
            f"Prefix: : <{ONTOLOGY_IRI}#>",
            "Prefix: xsd: <http://www.w3.org/2001/XMLSchema#>",
            "Prefix: rdfs: <http://www.w3.org/2000/01/rdf-schema#>",
            "Prefix: owl: <http://www.w3.org/2002/07/owl#>",
            "Prefix: prov: <http://www.w3.org/ns/prov#>",
            "Prefix: skos: <http://www.w3.org/2004/02/skos/core#>",
            "",
            f"Ontology: <{ONTOLOGY_IRI}>",
            "",
            f"Class: {cls}",
            "  Annotations:",
            f"    rdfs:label \"{humanize_identifier(cls)}\"@en,",
            f"    rdfs:comment \"{self._class_comment(table_name)}\"@en,",
            *prov_lines(concept_chunks),
        ]
        for e in self.parents.get(table_name, []):
            lines.append(f"  SubClassOf: {to_class_name(e['parent'])}")

        fk_by_col = {fk.column: fk for fk in table.foreign_keys}
        restrictions: List[str] = []
        for col in table.columns.values():
            if col.name in fk_by_col:
                fk = fk_by_col[col.name]
                if fk.references_table not in schema:
                    continue
                prop, rng = object_property_name_for_fk(fk, table_name), to_class_name(fk.references_table)
                rec = self.rel_meta.get(f"{table_name}.{col.name}", {})
                lines += ["", f"ObjectProperty: {prop}", "  Annotations:",
                          f"    rdfs:label \"{humanize_identifier(fk.predicate or col.name)}\"@en,",
                          f"    rdfs:comment \"{self._rel_comment(table_name, fk)}\"@en,",
                          *prov_lines(self._chunks_of(rec, concept_chunks)),
                          f"  Domain: {cls}", f"  Range: {rng}"]
            else:
                prop, rng = data_property_name(table_name, col.name), xsd_prefixed(col.xsd_type)
                rec = self.attr_meta.get(f"{table_name}.{col.name}", {})
                lines += ["", f"DataProperty: {prop}", "  Annotations:",
                          f"    rdfs:label \"{self._attr_label(table_name, col.name)}\"@en,",
                          f"    rdfs:comment \"{self._attr_comment(table_name, col)}\"@en,",
                          *prov_lines(self._chunks_of(rec, concept_chunks)),
                          f"  Domain: {cls}", f"  Range: {rng}"]
            restrictions.append(f"{prop} only {rng}")
            if col.primary_key or col.unique or col.nullable is False:
                restrictions.append(f"{prop} some {rng}")
        if restrictions:
            lines += ["", f"Class: {cls}"] + [f"  SubClassOf: {r}" for r in restrictions]
        lines += self.extra_axioms(table_name, schema)
        return "\n".join(lines)

    # ---------- traversal ----------
    def traversal(self, schema: Schema) -> List[str]:
        """Relation targets and is_a parents are processed before the concepts that depend on them."""
        ordering: Schema = {}
        for name, table in schema.items():
            extra = [ForeignKey(f"{IS_A_PSEUDO_FK}{e['parent']}", e["parent"], "id") for e in self.parents.get(name, [])]
            ordering[name] = replace(table, foreign_keys=list(table.foreign_keys) + extra)
        return traverse_schema_fk_order(ordering)

    # ---------- grounding validator ----------
    def _deterministic_names(self) -> Set[URIRef]:
        names: Set[URIRef] = set()
        for t in self.schema:
            g = direct_mapping_graph_for_table(t, self.schema)
            for typ in (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty):
                names |= {s for s in g.subjects(RDF.type, typ) if isinstance(s, URIRef)}
        return names

    def _supported_by_text(self, phrase: str) -> bool:
        p = name_key(phrase)
        if len(p) < 3:
            return False
        return any(p in t or fuzz.partial_ratio(p, t) >= TEXT_GROUNDING_THRESHOLD for t in self.chunk_texts_lower)

    def validate_grounding(self, candidate: Graph, delta: Graph, unit: str) -> List[str]:
        errors: List[str] = []
        for typ, kind in ((OWL.Class, "class"), (OWL.ObjectProperty, "object property"), (OWL.DatatypeProperty, "data property")):
            for s in set(delta.subjects(RDF.type, typ)):
                if not isinstance(s, URIRef) or not str(s).startswith(str(BASE)) or s in self.allowed_names:
                    continue
                local = str(s)[len(str(BASE)):]
                # Strip a "<Concept>_" scope prefix from property names before matching the text.
                phrase = local.split("_", 1)[1] if typ != OWL.Class and "_" in local else local
                labels = [str(l) for l in delta.objects(s, RDFS.label)]
                if not any(self._supported_by_text(x) for x in [phrase, *labels]):
                    errors.append(
                        f"New {kind} '{local}' is not supported by the source text; remove it or use a concept/property that the text mentions"
                    )
        return errors

    def evidence_block(self, table_name: str, max_items: int = 8) -> str:
        lines: List[str] = []
        rec = self.concepts.get(table_name, {})
        if rec.get("definition"):
            lines.append(f"Definition (extracted): {rec['definition']}")
        for ev in rec.get("evidence", [])[:max_items]:
            lines.append(f"- concept: \"{ev}\"")
        for key, r in self.attr_meta.items():
            if key.startswith(f"{table_name}."):
                for ev in r.get("evidence", [])[:2]:
                    lines.append(f"- attribute {key}: \"{ev}\"")
        for key, r in self.rel_meta.items():
            if key.startswith(f"{table_name}."):
                for ev in r.get("evidence", [])[:2]:
                    lines.append(f"- relation {key} -> {r.get('object')}: \"{ev}\"")
        for e in self.parents.get(table_name, []):
            lines.append(f"- is_a {table_name} -> {e['parent']}: \"{e.get('evidence', '')}\"")
        for v in self.class_values:
            if v["concept"] == table_name:
                lines.append(f"- every {table_name} has {v['attribute']} = {v['value']} {v.get('unit', '')}: \"{v.get('evidence', '')}\"")
        for l in self.class_links:
            if l["concept"] == table_name:
                lines.append(f"- every {table_name} {l['property']} {l['object']} ({l['object_type']}): \"{l.get('evidence', '')}\"")
        for lab in rec.get("labels", []):
            lines.append(f"- name ({lab.get('kind')}, {lab.get('lang')}): \"{lab.get('text')}\"")
        return "\n".join(lines) or "None"


# =========================================================
# TEXT-MODE LLM ROLES
# =========================================================

class TextJudgeLLM(JudgeLLM):
    def __init__(self, client, mode: TextMode):
        super().__init__(client)
        self.mode = mode

    def _build_prompt(self, table_name: str, direct_mapping: str, delta_ontology: str, schema_context: str,
                      foreign_keys_str: str, core_context: str, documents: str = "", external_context: str = "",
                      correction_hint: str = "", **_unused: Any) -> str:
        documents = documents[:5000] + "..." if len(documents) > 5000 else documents
        return f"""You are an ontology validation and refinement expert. The ontology is being learned from UNSTRUCTURED TEXT.
Review the fragment for concept '{table_name}'. The deterministic fragment was built from items an extractor found in the text,
each backed by a verbatim quote. It has already been merged into the core ontology; your output is added on top (union).

[DETERMINISTIC FRAGMENT (from text extraction)]
{direct_mapping}

[FRAGMENT UNDER REVIEW]
{delta_ontology}

[EVIDENCE QUOTES FOR '{table_name}']
{self.mode.evidence_block(table_name)}

[RELEVANT SOURCE TEXT PASSAGES]
{documents or 'None'}

[CURRENT CORE ONTOLOGY CONTEXT]
{core_context or 'None'}

[EXTERNAL ONTOLOGY HINTS]
{external_context or 'None'}

[CORRECTION INSTRUCTIONS FROM PREVIOUS PASS]
{correction_hint or 'None'}

[VALIDATION CRITERIA]
Critical:
1. Every class, property and axiom must be supported by the evidence quotes or source passages. No background-knowledge concepts.
2. Relation direction (Domain -> Range) and is-a direction (SubClassOf) must match what the text says.
3. No URI may be both owl:ObjectProperty and owl:DatatypeProperty; every property has exactly one Domain and one Range.
4. DataProperty ranges are XSD datatypes matching the values in the text (dates must not be xsd:string).
5. Do not duplicate a concept that already exists in the core under another name; reuse or align it instead.
6. Keep all deterministic classes/properties (do not rename them); you may only add to them.
   Keep its cardinality restrictions (exactly/min/max), value restrictions, skos labels and Individual blocks.

Important:
7. Labels and comments in clear English; comments should define the concept as the text describes it.
8. Add SubClassOf / DisjointWith only when the text supports it.
9. Add skos:exactMatch or owl:equivalentClass to external ontology IRIs only when the hints clearly match.

[REFINEMENT]
If the fragment is acceptable as is, answer APPROVED.
If you can fix problems or add text-supported improvements (better comments, missing SubClassOf, alignments),
answer APPROVED_WITH_CORRECTIONS and give the FULL corrected fragment.
Answer REJECTED only if you cannot produce a correct fragment.
Corrected fragments use the same Manchester Syntax subset as the deterministic fragment
(Class:/ObjectProperty:/DataProperty:/Individual: blocks; Annotations: with rdfs:label, rdfs:comment, skos:prefLabel,
skos:altLabel, prov:wasDerivedFrom, skos:exactMatch; SubClassOf: with a class or a restriction
'p some C' | 'p only C' | 'p value V' | 'p exactly|min|max N C'; DisjointWith:, EquivalentTo:, Domain:, Range:;
Individual blocks use Types:). Write one axiom per line. Literals must not contain double quotes.

[OUTPUT FORMAT]
Return exactly this structure and no extra text:
Decision: APPROVED | REJECTED | APPROVED_WITH_CORRECTIONS
Critical issues (must fix before merging): [list each issue on a new line, or "none"]
Important issues (should fix before merging): [list each issue on a new line, or "none"]
Minor issues (can fix in a later pass): [list each issue on a new line, or "none"]
Corrected fragment: [full corrected Manchester Syntax if Decision is not APPROVED, otherwise "N/A"]
"""


class TextOntologyLLM(OntologyLLM):
    """Optional Gen-LLM for the full Gen + Judge ablation (--gen-llm)."""

    def __init__(self, client, mode: TextMode):
        super().__init__(client)
        self.mode = mode

    def _build_prompt(self, table_name: str, direct_mapping: str, schema_str: str, foreign_keys_str: str,
                      documents: str, core_context: str, external_context: str, correction_hint: str) -> str:
        documents = documents[:5000] + "..." if len(documents) > 5000 else documents
        return f"""You are enriching an ontology learned from UNSTRUCTURED TEXT. Concept: '{table_name}'.
The deterministic fragment below was built from text items backed by verbatim quotes and is already merged into the core.
Produce a semantic enrichment delta in Manchester Syntax. Do not rename or remove deterministic elements.

[DETERMINISTIC FRAGMENT]
{direct_mapping}

[EVIDENCE QUOTES]
{self.mode.evidence_block(table_name)}

[RELEVANT SOURCE TEXT PASSAGES]
{documents or 'None'}

[CURRENT CORE ONTOLOGY CONTEXT]
{core_context or 'None'}

[EXTERNAL ONTOLOGY HINTS]
{external_context or 'None'}

[CORRECTION INSTRUCTIONS FROM PREVIOUS JUDGE PASS]
{correction_hint or 'None'}

[TASKS]
1. Improve rdfs:label / rdfs:comment of every element using how the text describes it.
2. Add SubClassOf / DisjointWith only where the text supports it.
3. Add skos:exactMatch / owl:equivalentClass to external IRIs only when the hints clearly match.
   Keep cardinality (exactly/min/max) and value restrictions, skos labels and Individual blocks of the deterministic fragment.
4. Add prov:wasDerivedFrom for every new or modified element.
5. Every property keeps exactly one Domain and one Range; DataProperty ranges are XSD datatypes.
6. Do not introduce concepts the text does not mention. Literals must not contain double quotes.

[OUTPUT]
"""


# =========================================================
# ENTRY POINT
# =========================================================

def run_text_enrichment(
    pseudo_schema_path: Path | str,
    extraction_path: Path | str,
    corpus_path: Path | str,
    out_dir: Path | str,
    model: str = app.DEFAULT_MODEL,
    use_llm: bool = True,
    use_gen_llm: bool = False,
    ontology_path: Path | str = "external_ontologies_none",
    core_owl_path: Path | str = "core_ontology/core.owl",
    llm_client: Optional[Any] = None,
) -> Path:
    out_dir = Path(out_dir)
    schema = load_schema_from_json(pseudo_schema_path)
    meta = load_schema_meta(pseudo_schema_path)
    chunks = json.loads(Path(extraction_path).read_text(encoding="utf-8")).get("chunks", {})
    mode = TextMode(schema, meta, chunks)

    output_path = out_dir / "enriched_ontology.owl"
    app.run_semantic_enrichment(
        schema_path=pseudo_schema_path,
        docs_path=corpus_path,
        ontology_path=ontology_path,
        core_owl_path=core_owl_path,
        output_path=output_path,
        direct_mappings_dir=out_dir / "direct_mappings",
        model=llm_client.model if llm_client is not None else model,
        use_llm=use_llm and llm_client is not None,
        schema=schema,
        gen_llm_factory=(lambda c: TextOntologyLLM(c, mode)) if use_gen_llm else None,
        judge_llm_factory=lambda c: TextJudgeLLM(c, mode),
        direct_mapping_fn=mode.direct_mapping,
        render_fn=mode.render,
        traversal_fn=mode.traversal,
        extra_validators=[mode.validate_grounding],
        title="RIGOR (text mode)",
        llm_client=llm_client,
    )
    return output_path
