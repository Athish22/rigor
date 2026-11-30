"""
RIGOR text mode - Stage 3: populate the learned ontology with instances from text
==================================================================================

Code-only by default: the Extractor already found grounded instances (extraction.json).
This module maps them onto the final ontology:
  * type        -> owl:Class                    (exact IRI from the pseudo-schema naming)
  * attributes  -> owl:DatatypeProperty         (class or superclass; value cast + XSD-checked)
  * relations   -> owl:ObjectProperty           (domain/range checked, subclass-aware)
  * same entity -> one IRI (normalised name + fuzzy match within a class)
  * provenance  -> prov:wasDerivedFrom <chunk IRI> on every individual (optional reification per triple)

Optional --kg-llm: a second, ontology-guided LLM pass per chunk that may only use the
ontology's classes/properties; its output is grounded with the same evidence check.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

from rdflib import BNode, Graph, Literal, Namespace, OWL, RDF, RDFS, URIRef, XSD
from thefuzz import fuzz

from app import BASE, PROV, SKOS, OpenRouterLLM, ensure_namespaces, to_class_name, uri
from text_app import INST, cast_value, chunk_iri, instance_iri
from text_extraction import is_grounded, name_key, parse_json_object, to_attribute_name, to_predicate_name

logging.getLogger("rdflib.term").setLevel(logging.CRITICAL)  # ill-typed literals are expected and handled

ENTITY_FUZZ_THRESHOLD = 92
PROPERTY_FUZZ_THRESHOLD = 85


def load_owl(path: Path | str) -> Graph:
    g = Graph()
    g.parse(str(path), format="xml")
    return g


class OntologyView:
    """Class hierarchy and property signatures of the final ontology."""

    def __init__(self, onto: Graph):
        self.g = onto
        self.classes: Set[URIRef] = {c for c in onto.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)}
        self.supers: Dict[URIRef, Set[URIRef]] = {c: self._ancestors(c) for c in self.classes}
        self.dataprops = {p for p in onto.subjects(RDF.type, OWL.DatatypeProperty) if isinstance(p, URIRef)}
        self.objprops = {p for p in onto.subjects(RDF.type, OWL.ObjectProperty) if isinstance(p, URIRef)}
        self.domain = {p: next(onto.objects(p, RDFS.domain), None) for p in self.dataprops | self.objprops}
        self.range = {p: next(onto.objects(p, RDFS.range), None) for p in self.dataprops | self.objprops}

    def _ancestors(self, c: URIRef) -> Set[URIRef]:
        seen, stack = {c}, [c]
        while stack:
            for p in self.g.objects(stack.pop(), RDFS.subClassOf):
                if isinstance(p, URIRef) and p not in seen:
                    seen.add(p)
                    stack.append(p)
        return seen

    def is_a(self, c: URIRef, target: Optional[URIRef]) -> bool:
        return target is None or target == OWL.Thing or target in self.supers.get(c, {c})

    def props_for(self, cls: URIRef, props: Set[URIRef]) -> List[URIRef]:
        return [p for p in props if self.domain.get(p) is not None and self.is_a(cls, self.domain[p])]


def _local(u: URIRef) -> str:
    return str(u).split("#")[-1].split("/")[-1]


def _match_prop(view: OntologyView, cls: URIRef, name: str, props: Set[URIRef]) -> Optional[URIRef]:
    """Exact scoped name on the class or any superclass, else fuzzy among properties whose domain covers the class."""
    for anc in view.supers.get(cls, {cls}):
        cand = uri(f"{_local(anc)}_{name}")
        if cand in props:
            return cand
    best, score = None, 0
    key = name_key(name)
    for p in view.props_for(cls, props):
        local = _local(p)
        pname = local.split("_", 1)[1] if "_" in local else local
        s = fuzz.ratio(key, name_key(pname))
        if s > score:
            best, score = p, s
    return best if score >= PROPERTY_FUZZ_THRESHOLD else None


class KGBuilder:
    def __init__(self, view: OntologyView, reify: bool = False):
        self.view = view
        self.reify = reify
        self.kg = Graph()
        ensure_namespaces(self.kg)
        self.kg.bind("inst", INST)
        self.entities: Dict[URIRef, Dict[str, URIRef]] = defaultdict(dict)  # class -> name_key -> individual
        self.report: Dict[str, Any] = {"individuals": 0, "data_assertions": 0, "object_assertions": 0, "skipped": []}

    def _skip(self, what: str, reason: str) -> None:
        self.report["skipped"].append({"item": what, "reason": reason})

    def individual(self, name: str, cls: URIRef, chunk: Optional[str]) -> URIRef:
        key = name_key(name) or name.lower()
        bucket = self.entities[cls]
        ind = bucket.get(key)
        if ind is None:
            for k, existing in bucket.items():
                if fuzz.ratio(k, key) >= ENTITY_FUZZ_THRESHOLD:
                    ind = existing
                    break
        if ind is None:
            base_iri = instance_iri(_local(cls), name)
            ind, n = base_iri, 2
            while (ind, RDF.type, OWL.NamedIndividual) in self.kg:
                ind = URIRef(f"{base_iri}_{n}")
                n += 1
            self.kg.add((ind, RDF.type, OWL.NamedIndividual))
            self.kg.add((ind, RDF.type, cls))
            self.kg.add((ind, RDFS.label, Literal(name)))
            self.report["individuals"] += 1
        bucket[key] = ind
        if chunk:
            self.kg.add((ind, PROV.wasDerivedFrom, chunk_iri(chunk)))
        return ind

    def find_by_name(self, name: str) -> Optional[Tuple[URIRef, URIRef]]:
        key = name_key(name)
        best, score = None, 0
        for cls, bucket in self.entities.items():
            for k, ind in bucket.items():
                s = 100 if k == key else fuzz.ratio(k, key)
                if s > score:
                    best, score = (ind, cls), s
        return best if score >= ENTITY_FUZZ_THRESHOLD else None

    def _assert(self, s: URIRef, p: URIRef, o: Any, chunk: Optional[str]) -> bool:
        """Add a triple (+ optional reified provenance). Returns False if it was already present."""
        if (s, p, o) in self.kg:
            return False
        self.kg.add((s, p, o))
        if self.reify and chunk:
            st = BNode()
            self.kg.add((st, RDF.type, RDF.Statement))
            self.kg.add((st, RDF.subject, s))
            self.kg.add((st, RDF.predicate, p))
            self.kg.add((st, RDF.object, o))
            self.kg.add((st, PROV.wasDerivedFrom, chunk_iri(chunk)))
        return True

    def add_labels(self, ind: URIRef, labels: List[Dict[str, Any]]) -> None:
        """Official name -> skos:prefLabel (one per language), other names/abbreviations -> skos:altLabel."""
        pref_langs = {l.language for l in self.kg.objects(ind, SKOS.prefLabel)}
        for lab in labels or []:
            text, lang = str(lab.get("text") or "").strip(), lab.get("lang") or None
            if not text:
                continue
            if lab.get("kind") == "official" and lang not in pref_langs:
                pref_langs.add(lang)
                self.kg.add((ind, SKOS.prefLabel, Literal(text, lang=lang)))
            else:
                self.kg.add((ind, SKOS.altLabel, Literal(text, lang=lang)))

    def add_ontology_individuals(self) -> None:
        """Individuals the ontology already names (objects of class-level 'value' axioms) belong in the KG too."""
        for ind in set(self.view.g.subjects(RDF.type, OWL.NamedIndividual)):
            if not isinstance(ind, URIRef):
                continue
            types = [c for c in self.view.g.objects(ind, RDF.type) if c in self.view.classes]
            label = next(iter(self.view.g.objects(ind, RDFS.label)), None)
            if not types or label is None:
                continue
            self.entities[types[0]][name_key(str(label)) or str(label).lower()] = ind
            if (ind, RDF.type, OWL.NamedIndividual) not in self.kg:
                self.kg.add((ind, RDF.type, OWL.NamedIndividual))
                for c in types:
                    self.kg.add((ind, RDF.type, c))
                self.kg.add((ind, RDFS.label, Literal(str(label))))
                for src in self.view.g.objects(ind, PROV.wasDerivedFrom):
                    self.kg.add((ind, PROV.wasDerivedFrom, src))
                self.report["individuals"] += 1

    def add_instances(self, instances: List[Dict[str, Any]]) -> None:
        self.add_ontology_individuals()
        typed: List[Tuple[Dict[str, Any], URIRef, URIRef]] = []
        # Pass 1: individuals (so relation objects can be resolved regardless of order)
        for inst in instances:
            cls = uri(to_class_name(inst["type"]))
            if cls not in self.view.classes:
                self._skip(f"{inst['name']} : {inst['type']}", "type is not a class in the ontology")
                continue
            ind = self.individual(inst["name"], cls, inst.get("chunk"))
            self.add_labels(ind, inst.get("labels"))
            typed.append((inst, cls, ind))

        # Pass 2: data and object assertions
        for inst, cls, ind in typed:
            chunk = inst.get("chunk")
            for attr, value in (inst.get("attributes") or {}).items():
                prop = _match_prop(self.view, cls, to_attribute_name(attr), self.view.dataprops)
                if prop is None:
                    self._skip(f"{inst['name']}.{attr}", "no matching data property for this class")
                    continue
                lit = cast_value(value, self.view.range.get(prop) or XSD.string)
                if lit is None:
                    self._skip(f"{inst['name']}.{attr}={value!r}", f"value does not fit range {self.view.range.get(prop)}")
                    continue
                if self._assert(ind, prop, lit, chunk):
                    self.report["data_assertions"] += 1

            for rel in inst.get("relations") or []:
                pred, obj_name = to_predicate_name(rel.get("predicate", "")), str(rel.get("object", "")).strip()
                prop = _match_prop(self.view, cls, pred, self.view.objprops)
                if prop is None:
                    self._skip(f"{inst['name']} {pred} {obj_name}", "no matching object property for this class")
                    continue
                rng = self.view.range.get(prop)
                found = self.find_by_name(obj_name)
                if found is None:
                    if rng is None or rng not in self.view.classes:
                        self._skip(f"{inst['name']} {pred} {obj_name}", "object not found and property range unknown")
                        continue
                    obj = self.individual(obj_name, rng, chunk)  # typed by the property's range
                else:
                    obj, obj_cls = found
                    if not self.view.is_a(obj_cls, rng):
                        self._skip(f"{inst['name']} {pred} {obj_name}", f"object type {_local(obj_cls)} violates range {_local(rng)}")
                        continue
                if self._assert(ind, prop, obj, chunk):
                    self.report["object_assertions"] += 1


VALIDATION_QUERIES = {
    "individuals_per_class": """
        SELECT ?class (COUNT(DISTINCT ?i) AS ?n) WHERE {
            ?i a owl:NamedIndividual ; a ?class . FILTER(?class != owl:NamedIndividual)
        } GROUP BY ?class ORDER BY DESC(?n)""",
    "domain_violations": """
        SELECT ?s ?p WHERE {
            ?s ?p ?o . ?p rdfs:domain ?d . ?s a owl:NamedIndividual .
            FILTER NOT EXISTS { ?s a ?c . ?c rdfs:subClassOf* ?d }
        }""",
    "range_violations": """
        SELECT ?s ?p ?o WHERE {
            ?s ?p ?o . ?p a owl:ObjectProperty ; rdfs:range ?r .
            FILTER NOT EXISTS { ?o a ?c . ?c rdfs:subClassOf* ?r }
        }""",
}


def validate_kg(kg: Graph, onto: Graph) -> Dict[str, Any]:
    merged = Graph()
    merged += onto
    merged += kg
    ns = {"owl": OWL, "rdfs": RDFS}
    out: Dict[str, Any] = {}
    for name, q in VALIDATION_QUERIES.items():
        rows = list(merged.query(q, initNs=ns))
        if name == "individuals_per_class":
            out[name] = {_local(r[0]): int(r[1]) for r in rows}
        else:
            out[name] = [" ".join(_local(x) for x in r) for r in rows]
    return out


# =========================================================
# OPTIONAL ONTOLOGY-GUIDED LLM PASS (--kg-llm)
# =========================================================

def ontology_signature(view: OntologyView, max_items: int = 300) -> str:
    lines = [f"Class {_local(c)}" + (f" subClassOf {', '.join(_local(s) for s in view.supers[c] - {c})}" if view.supers[c] - {c} else "")
             for c in sorted(view.classes, key=str) if str(c).startswith(str(BASE))]
    for p in sorted(view.dataprops, key=str):
        lines.append(f"DataProperty {_local(p)}  domain {_local(view.domain[p]) if view.domain[p] else '?'}  range {_local(view.range[p]) if view.range[p] else '?'}")
    for p in sorted(view.objprops, key=str):
        lines.append(f"ObjectProperty {_local(p)}  domain {_local(view.domain[p]) if view.domain[p] else '?'}  range {_local(view.range[p]) if view.range[p] else '?'}")
    return "\n".join(lines[:max_items])


def llm_instance_pass(client: OpenRouterLLM, view: OntologyView, chunks: Dict[str, str], cache_dir: Path) -> List[Dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    signature = ontology_signature(view)
    found: List[Dict[str, Any]] = []
    for cid, text in chunks.items():
        cache = cache_dir / (re.sub(r"[^A-Za-z0-9_.-]", "_", cid) + ".json")
        if cache.exists() and json.loads(cache.read_text(encoding="utf-8")).get("chunk_text") == text:
            res = json.loads(cache.read_text(encoding="utf-8"))["result"]
        else:
            prompt = f"""Extract the specific individuals (instances) mentioned in the TEXT and the facts about them,
using ONLY the classes and properties of this ontology. Property names below are scoped as <Class>_<name>;
in your output use just <name>.

[ONTOLOGY]
{signature}

[RULES]
- type must be one of the ontology classes.
- attributes / relations must correspond to properties whose domain is the type (or its superclass).
- Every instance needs "evidence": a short quote copied VERBATIM from the TEXT.

[OUTPUT JSON]
{{"instances": [{{"name": "", "type": "", "attributes": {{"<name>": "<value>"}},
                 "relations": [{{"predicate": "<name>", "object": "<instance name>"}}], "evidence": ""}}]}}

[TEXT]
{text}
"""
            res = parse_json_object(client.generate(prompt, temperature=0.1, max_tokens=6000,
                                                    system="Return only one JSON object, no prose.", tag="kg")) or {}
            cache.write_text(json.dumps({"chunk_text": text, "result": res}, ensure_ascii=False, indent=2), encoding="utf-8")
        for it in res.get("instances") or []:
            if isinstance(it, dict) and it.get("name") and it.get("type") and is_grounded(it.get("evidence", ""), text):
                found.append({**it, "chunk": cid})
    return found


# =========================================================
# ENTRY POINT
# =========================================================

def run_text_to_kg(
    ontology_path: Path | str,
    extraction_path: Path | str,
    out_dir: Path | str,
    client: Optional[OpenRouterLLM] = None,
    use_kg_llm: bool = False,
    reify: bool = False,
) -> Path:
    out_dir = Path(out_dir)
    onto = load_owl(ontology_path)
    view = OntologyView(onto)
    extraction = json.loads(Path(extraction_path).read_text(encoding="utf-8"))
    instances = list(extraction.get("instances", []))
    print(f"\n[KG] Ontology: {len(view.classes)} classes, {len(view.dataprops)} data props, {len(view.objprops)} object props")
    print(f"[KG] {len(instances)} grounded instances from extraction")

    if use_kg_llm:
        if client is None:
            print("[KG] --kg-llm requested but no LLM client; skipping second pass")
        else:
            extra = llm_instance_pass(client, view, extraction.get("chunks", {}), out_dir / "raw_kg_extractions")
            print(f"[KG] Ontology-guided LLM pass: {len(extra)} grounded instances")
            instances += extra

    builder = KGBuilder(view, reify=reify)
    builder.add_instances(instances)
    report = builder.report
    report["validation"] = validate_kg(builder.kg, onto)

    kg_path = out_dir / "kg.ttl"
    builder.kg.serialize(str(kg_path), format="turtle")
    (out_dir / "kg_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[KG] {report['individuals']} individuals, {report['data_assertions']} data + "
          f"{report['object_assertions']} object assertions, {len(report['skipped'])} skipped")
    print(f"[KG] Domain violations: {len(report['validation']['domain_violations'])}, "
          f"range violations: {len(report['validation']['range_violations'])}")
    print(f"[KG] -> {kg_path}")
    return kg_path
