"""
======================================
Set OPENROUTER_API_KEY before running:
    Windows : set OPENROUTER_API_KEY=your_key_here
"""

import json
import re
import os
import requests
import warnings
from datetime import datetime, timezone         
from typing import Dict, List, Any

from rdflib import Graph, Namespace, URIRef, RDF, RDFS, OWL, XSD  

warnings.filterwarnings("ignore")

# =========================================================
# CONFIGURATION
# =========================================================

SCHEMA_PATH        = "path_to_schema"
DOCS_PATH          = "path_to_docs"
ONTOLOGY_PATH      = "path_external_ontologies"
CORE_OWL_PATH      = "path_to_core_ontology"
OUTPUT_PATH        = "./enriched_ontology_anthropic.owl"
DIRECT_MAPPINGS_DIR = "./direct_mappings"
ONTOLOGY_IRI       = "http://example.org/ontology"


# =========================================================
# SQL -> XSD DATATYPE MAPPING
# =========================================================

SQL_TO_XSD = {
    "INTEGER":"xsd:integer","INT":"xsd:integer","SMALLINT":"xsd:integer",
    "BIGINT":"xsd:integer","TINYINT":"xsd:boolean","BOOLEAN":"xsd:boolean",
    "BOOL":"xsd:boolean","FLOAT":"xsd:float","DOUBLE":"xsd:double",
    "DECIMAL":"xsd:decimal","NUMERIC":"xsd:decimal","TEXT":"xsd:string",
    "VARCHAR":"xsd:string","CHAR":"xsd:string","CLOB":"xsd:string",
    "TIMESTAMP":"xsd:dateTime","DATETIME":"xsd:dateTime","DATE":"xsd:date",
    "TIME":"xsd:time","BLOB":"xsd:base64Binary",
}

def get_xsd_type(sql_type):
    return SQL_TO_XSD.get(str(sql_type).upper().split("(")[0].strip(), "xsd:string")

def to_class_name(name):
    return "".join(p.capitalize() for p in name.split("_"))

# =========================================================
# SCHEMA LOADING & PARSING
# =========================================================

def load_schema_from_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def parse_table(table_name, table_value):
    columns, foreign_keys = {}, {}
    if "columns" in table_value and isinstance(table_value["columns"], dict):
        columns = table_value["columns"]
        for fk in table_value.get("foreign_keys", []):
            col, ref_table, ref_col = fk.get("column"), fk.get("references_table"), fk.get("references_column")
            if col and ref_table and ref_col:
                foreign_keys[col] = (ref_table, ref_col)
    else:
        columns = table_value
    return columns, foreign_keys

def detect_primary_key(table_name, columns):
    col_names = list(columns.keys())
    if "id" in col_names: return "id"
    for c in [f"{table_name}_id", f"{table_name.rstrip('s')}_id"]:
        if c in col_names: return c
    for col, dtype in columns.items():
        if get_xsd_type(dtype) == "xsd:integer": return col
    return col_names[0]

def infer_foreign_keys(table_name, columns, all_tables, pk_index):
    own_pk = pk_index[table_name]
    fks = {}
    for col, dtype in columns.items():
        if str(dtype).upper() == "TINYINT": continue
        if get_xsd_type(dtype) != "xsd:integer": continue
        if col == own_pk: continue
        parent = None
        if col.endswith("_id"):
            base = col[:-3]
            if base in all_tables and base != table_name: parent = base
        if parent is None and col.endswith("id") and not col.endswith("_id"):
            base = col[:-2]
            if base in all_tables and base != table_name: parent = base
        if parent is None and col in all_tables and col != table_name: parent = col
        if parent:
            fks[col] = (parent, pk_index.get(parent, f"{parent}_id"))
    return fks

# =========================================================
# EXTRACT RELEVANT SCHEMA SUBSET
# =========================================================

def extract_relevant_schema(table_name, full_schema):
    relevant = {table_name: full_schema[table_name]}
    for fk in full_schema[table_name].get("foreign_keys", []):
        ref = fk.get("references_table")
        if ref and ref in full_schema:
            relevant[ref] = full_schema[ref]
    return json.dumps(relevant, indent=2)

# =========================================================
# DIRECT MAPPING + MANCHESTER GENERATOR
# =========================================================

def generate_manchester(schema, ontology_iri):
    timestamp = datetime.now(timezone.utc).isoformat()   
    parsed = {}
    for tname, tval in schema.items():
        cols, fks = parse_table(tname, tval)
        parsed[tname] = {"columns": cols, "fks": fks}
    pk_index = {t: detect_primary_key(t, parsed[t]["columns"]) for t in parsed}
    all_tables = set(parsed.keys())
    for tname, data in parsed.items():
        if not data["fks"]:
            data["fks"] = infer_foreign_keys(tname, data["columns"], all_tables, pk_index)

    lines = [
        "Prefix: xsd:  <http://www.w3.org/2001/XMLSchema#>",
        "Prefix: prov: <http://www.w3.org/ns/prov#>",
        "Prefix: owl:  <http://www.w3.org/2002/07/owl#>",
        "", f"Ontology: <{ontology_iri}>", "",
        "Annotations:",
        f'    prov:generatedAtTime "{timestamp}"^^xsd:dateTime,',
        "    prov:wasGeneratedBy :DirectMappingActivity", "",
    ]
    for tname, data in parsed.items():
        cn, cols, fks, pk = to_class_name(tname), data["columns"], data["fks"], pk_index[tname]
        lines += [f"Class: {cn}", f"    HasKey: {pk}", ""]
        for col, (ref_table, _) in fks.items():
            lines += [f"ObjectProperty: has{to_class_name(ref_table)}",
                      f"    Domain: {cn}", f"    Range:  {to_class_name(ref_table)}", ""]
        for col, dtype in cols.items():
            if col == pk or col in fks: continue
            lines += [f"DataProperty: {col}", f"    Domain: {cn}",
                      f"    Range:  {get_xsd_type(dtype)}", ""]
    lines += [
        "Individual: DirectMappingActivity", "    Types: prov:Activity",
        "    Facts:", "        prov:used SchemaJSON,",
        "        prov:wasAssociatedWith OntologyGeneratorScript", "",
        "Individual: SchemaJSON", "    Types: prov:Entity", "",
        "Individual: OntologyGeneratorScript", "    Types: prov:SoftwareAgent", "",
    ]
    return "\n".join(lines)

def generate_direct_mapping(table_name, full_schema):
    """Generate Manchester Syntax for a single table + its FK targets."""
    sub_schema = {table_name: full_schema[table_name]}
    for fk in full_schema[table_name].get("foreign_keys", []):
        ref = fk.get("references_table")
        if ref and ref in full_schema:
            sub_schema[ref] = full_schema[ref]
    return generate_manchester(sub_schema, ONTOLOGY_IRI)

# =========================================================
# DOCUMENT RETRIEVER
# =========================================================

class SimpleDocumentLoader:
    def __init__(self, docs_path):
        self.docs_path = docs_path
        self.documents = []

    def load(self):
        print(f"Loading documents from {self.docs_path}...")
        if not os.path.exists(self.docs_path):
            print(f"  Warning: path not found: {self.docs_path}")
            return self.documents
        for root, _, files in os.walk(self.docs_path):
            for file in files:
                fp = os.path.join(root, file)
                try:
                    if file.endswith((".txt", ".md", ".csv", ".json")):
                        content = open(fp, "r", encoding="utf-8", errors="ignore").read()
                        self.documents.append({"content": content, "metadata": {"source": file}})
                    elif file.endswith(".docx"):
                        try:
                            import docx
                            content = "\n".join(p.text for p in docx.Document(fp).paragraphs)
                            self.documents.append({"content": content, "metadata": {"source": file}})
                        except ImportError:
                            print(f"  Skipping {file} (python-docx not installed)")
                    elif file.endswith(".pdf"):
                        try:
                            import PyPDF2
                            with open(fp, "rb") as f:
                                content = "".join(p.extract_text() for p in PyPDF2.PdfReader(f).pages)
                            self.documents.append({"content": content, "metadata": {"source": file}})
                        except ImportError:
                            print(f"  Skipping {file} (PyPDF2 not installed)")
                except Exception as e:
                    print(f"  Error: {file}: {e}")
        print(f"Loaded {len(self.documents)} documents")
        return self.documents

def create_document_retriever(docs_path):
    documents = SimpleDocumentLoader(docs_path).load()
    def retrieve(query, top_k=3):
        q = query.lower()
        scored = sorted(
            [(sum(d["content"].lower().count(w) for w in q.split() if len(w) > 2), d["content"])
             for d in documents if any(w in d["content"].lower() for w in q.split() if len(w) > 2)],
            reverse=True
        )
        return [s[1] for s in scored[:top_k]]
    return retrieve

# =========================================================
# ONTOLOGY PROCESSOR
# =========================================================

def create_ontology_processor(ontology_path):
    def get_info(class_name):
        info = []
        if not os.path.exists(ontology_path):
            return [f"Path not found: {ontology_path}"]
        base = Namespace("http://example.org/ontology#")
        for root, _, files in os.walk(ontology_path):
            for file in files:
                if not file.endswith((".owl", ".rdf", ".ttl")): continue
                try:
                    g = Graph()
                    g.parse(os.path.join(root, file), format="xml")
                    cu = base[class_name]
                    if (cu, RDF.type, OWL.Class) in g:
                        info.append(f"Found {class_name} in {file}")
                        for sc in g.objects(cu, RDFS.subClassOf):
                            info.append(f"  SubClassOf: {sc}")
                        for p in g.subjects(RDFS.domain, cu):
                            info.append(f"  Property: {str(p).split('#')[-1]}")
                except Exception:
                    pass
        return info or [f"No info for {class_name}"]
    return get_info

# =========================================================
# LLM OUTPUT CLEANING
# =========================================================

def clean_llm_output(llm_output):
    keep = ["class:", "dataproperty:", "objectproperty:", "annotations:",
            "subclassof:", "domain", "range", "prov:", "rdfs:"]
    return "\n".join(
        line for line in llm_output.split("\n")
        if line.strip() and any(line.strip().lower().startswith(k) for k in keep)
    )

# =========================================================
# ONTOLOGY PARSER — block-based
# =========================================================

def parse_llm_ontology(llm_output, core_graph):
    temp = Graph()
    temp.namespace_manager = core_graph.namespace_manager
    base = Namespace("http://example.org/ontology#")
    prov = Namespace("http://www.w3.org/ns/prov#")
    temp.bind("owl", OWL); temp.bind("xsd", XSD); temp.bind("rdfs", RDFS)
    temp.bind("prov", prov); temp.bind("", base)

    XSD_TYPES = {
        "string": XSD.string, "integer": XSD.integer, "float": XSD.float,
        "boolean": XSD.boolean, "datetime": XSD.dateTime, "date": XSD.date,
        "time": XSD.time, "decimal": XSD.decimal,
    }

    # Split into blocks
    blocks, cur = [], []
    for line in llm_output.split("\n"):
        s = line.strip()
        if not s: continue
        if any(s.lower().startswith(k) for k in ["class:", "dataproperty:", "objectproperty:"]):
            if cur: blocks.append(cur)
            cur = [s]
        else:
            cur.append(s)
    if cur: blocks.append(cur)

    cur_elem = None
    for block in blocks:
        hdr, rest = block[0], block[1:]

        def fv(kw):
            for l in rest:
                if l.lower().strip().startswith(kw):
                    parts = l.strip().split(None, 1)
                    return parts[1].strip() if len(parts) > 1 else None
            return None

        try:
            low = hdr.lower()
            if low.startswith("class:"):
                name = hdr.split(":", 1)[1].strip()
                uri  = base[name]
                temp.add((uri, RDF.type, OWL.Class))
                cur_elem = uri
                sc = fv("subclassof:")
                if sc: temp.add((uri, RDFS.subClassOf, base[sc]))

            elif low.startswith("dataproperty:"):
                name = hdr.split(":", 1)[1].strip()
                dom, rng = fv("domain"), fv("range")
                if not dom or not rng:
                    print(f"  Skip DataProperty '{name}': missing domain/range"); continue
                uri = base[name]
                temp.add((uri, RDF.type, OWL.DatatypeProperty))
                temp.add((uri, RDFS.domain, base[dom]))
                temp.add((uri, RDFS.range, XSD_TYPES.get(rng.lower().replace("xsd:", ""), XSD.string)))
                cur_elem = uri

            elif low.startswith("objectproperty:"):
                name = hdr.split(":", 1)[1].strip()
                dom, rng = fv("domain"), fv("range")
                if not dom or not rng:
                    print(f"  Skip ObjectProperty '{name}': missing domain/range"); continue
                uri = base[name]
                temp.add((uri, RDF.type, OWL.ObjectProperty))
                temp.add((uri, RDFS.domain, base[dom]))
                temp.add((uri, RDFS.range, base[rng]))
                cur_elem = uri

            for l in rest:
                if "prov:wasderivedfrom" in l.lower() and cur_elem:
                    m = re.search(r"<(.*?)>", l)
                    if m: temp.add((cur_elem, prov.wasDerivedFrom, URIRef(m.group(1))))

        except Exception as e:
            print(f"  Skip block '{hdr[:40]}': {e}")

    print(f"  Parsed: {len(list(temp.subjects(RDF.type, OWL.Class)))} classes, "
          f"{len(list(temp.subjects(RDF.type, OWL.DatatypeProperty)))} dataprops, "
          f"{len(list(temp.subjects(RDF.type, OWL.ObjectProperty)))} objectprops")
    return temp

# =========================================================
# OPENROUTER + LLM WRAPPER
# =========================================================

class OpenRouterLLM:
    def __init__(self, api_key, model="anthropic/claude-opus-4.6"):
        self.api_key  = api_key
        self.model    = model
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"

    def generate(self, prompt):
        print(f"  Calling OpenRouter ({self.model})...")
        try:
            r = requests.post(self.base_url, timeout=120,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={"model": self.model, "messages": [{"role": "user", "content": prompt}],
                      "temperature": 0.7, "max_tokens": 5000})
            if r.status_code != 200:
                print(f"  ERROR {r.status_code}: {r.text[:200]}"); return ""
            content = r.json()["choices"][0]["message"]["content"]
            print(f"  Received {len(content)} chars")
            return content
        except requests.exceptions.Timeout:
            print("  ERROR: timed out"); return ""
        except Exception as e:
            print(f"  ERROR: {e}"); return ""

class OntologyLLM:
    def __init__(self, client):
        self.client = client

    def generate(self, table_name, direct_mapping, schema_str, documents, existing_ontology):
        prompt   = self._prompt(table_name, direct_mapping, schema_str, documents, existing_ontology)
        response = self.client.generate(prompt)
        if not response: return ""
        return clean_llm_output(response)

    def _prompt(self, table_name, direct_mapping, schema_str, documents, existing_ontology):
        if len(documents) > 5000: documents = documents[:5000] + "..."
        return f"""You are receiving a direct mapping draft for database table '{table_name}'. Your role is semantic enrichment — not schema reconstruction. The structural coverage is already guaranteed by the direct mapping draft. Do not redeclare what is already there unless you are upgrading it. Do not change existing property or class names.



[CONTEXT]

- Direct Mapping Draft for this table: {direct_mapping}

- Database Schema: {schema_str}

- Relevant Documents: {documents}

- Existing Core Ontology Knowledge: {existing_ontology}


[MANDATORY TASKS]

You MUST perform ALL of the following. These are not optional.
1. LABELS AND COMMENTS (Required): Add rdfs:label in English and rdfs:comment to every class and property. For abbreviated or non-English names, expand them in the label and explain them in the comment. For properties encoding units in their name (e.g., radiation_amount_in_gray, ASAT_μmol_per_l), document the unit in the comment.
2. PROVENANCE (Required): Every class and property MUST include prov:wasDerivedFrom referencing its source table or column
3. FOREIGN KEY RESOLUTION (Required): For every column that participates in a foreign key constraint, replace its DataProperty with an owl:ObjectProperty pointing to the referenced class. Remove the original DataProperty — do not keep both. Example: patient_id as a foreign key to PatientData should become a hasPatientData ObjectProperty; the patient_id DataProperty must then be dropped.
4. ETL ARTEFACT REMOVAL (Required): Remove any property that represents a database system or ETL field with no clinical meaning. Properties whose names begin with s_ (e.g., s_ColLineage, s_Generation, s_GUID, s_Lineage) must be excluded.
5. SUBCLASSOF HIERARCHY (Required): Add SubClassOf axioms where a natural specialization exists. Use only fully qualified OWL IRIs — SubClassOf owl:Thing must reference http://www.w3.org/2002/07/owl#Thing, not a local namespace.
6. ANNOTATIONS FOR ENCODED VALUES (Required): If a DataProperty has an integer range but represents a categorical or ordinal concept (e.g., ecog_stage, asa_score, her_2_status), add an rdfs:comment documenting the value encoding.

[STRICT CONSTRAINTS]

- TYPE CONSISTENCY: A URI must not be declared as both owl:ObjectProperty and owl:DatatypeProperty.
- DOMAIN AND RANGE: Every property MUST declare exactly one rdfs:domain and one rdfs:range.
- STANDARD DATATYPES: All DataProperty ranges must use XSD datatypes.
- NO REDUNDANT FK DATAPROPERTIES: Once a FK column is resolved to an ObjectProperty, the original DataProperty must not appear in the output.
- CORRECT OWL IRIS: Use http://www.w3.org/2002/07/owl#Thing, not a local namespace equivalent.

[EXAMPLE FORMAT]

Class: {table_name}

  Annotations:
    rdfs:label "Human-readable class name"@en,
    rdfs:comment "Description of what this class represents clinically"@en,
    prov:wasDerivedFrom <http://example.org/provenance/{table_name}>


DataProperty: has_column_name

  Domain: {table_name}
  Range: xsd:datatype
  Annotations:
    rdfs:label "Human-readable property name"@en,
    rdfs:comment "Description including units or encoding if applicable"@en,
    prov:wasDerivedFrom <http://example.org/provenance/{table_name}/column_name>


ObjectProperty: relatedClass

  Domain: {table_name}
  Range: ReferencedClass
  Annotations:
    rdfs:label "Human-readable property name"@en,
    rdfs:comment "Description of the relationship"@en,
    prov:wasDerivedFrom <http://example.org/provenance/{table_name}/fk_column>

Output ONLY Manchester Syntax and nothing else.

[OUTPUT]
"""

# =========================================================
# MAIN PIPELINE
# =========================================================

def run_semantic_enrichment(
    schema_path=SCHEMA_PATH, docs_path=DOCS_PATH, ontology_path=ONTOLOGY_PATH,
    core_owl_path=CORE_OWL_PATH, output_path=OUTPUT_PATH,
    direct_mappings_dir=DIRECT_MAPPINGS_DIR,
):
    print("=" * 60)
    print("Semantic Enrichment Pipeline")
    print("=" * 60)

    os.makedirs(direct_mappings_dir, exist_ok=True)

    print("\n1. Loading schema...")
    full_schema = load_schema_from_json(schema_path)
    print(f"   {len(full_schema)} tables")

    print("\n2. Document retriever...")
    try:   doc_retriever = create_document_retriever(docs_path)
    except Exception as e:
        print(f"   Warning: {e}"); doc_retriever = lambda x: []

    print("\n3. Ontology processor...")
    try:   ontology_processor = create_ontology_processor(ontology_path)
    except Exception as e:
        print(f"   Warning: {e}"); ontology_processor = lambda x: []

    print("\n4. Core ontology...")
    core = Graph()
    core.bind("owl", OWL); core.bind("xsd", XSD); core.bind("rdfs", RDFS)
    core.bind("", Namespace("http://example.org/ontology#"))
    if os.path.exists(core_owl_path):
        try:   core.parse(core_owl_path, format="xml"); print(f"   {len(core)} triples loaded")
        except Exception as e: print(f"   Warning: {e}")
    else:
        print("   No core ontology — starting empty")

    print("\n5. OpenRouter...")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("   ERROR: OPENROUTER_API_KEY not set.")
        print("   Windows : set OPENROUTER_API_KEY=your_key")
        print("   Linux   : export OPENROUTER_API_KEY=your_key")
        return
    llm = OntologyLLM(OpenRouterLLM(api_key))
    print("   Ready")

    total = len(full_schema)
    print(f"\n6. Processing {total} tables...")
    for idx, table_name in enumerate(full_schema.keys(), start=1):
        print(f"\n{'='*50}\n[{idx}/{total}] {table_name}\n{'='*50}")
        try:
            dm = generate_direct_mapping(table_name, full_schema)
            dm_file = os.path.join(direct_mappings_dir, f"{table_name}_direct.owl")
            with open(dm_file, "w", encoding="utf-8") as f: f.write(dm)
            print(f"   Direct mapping saved: {dm_file}")

            response = llm.generate(
                table_name=table_name,
                direct_mapping=dm,
                schema_str=extract_relevant_schema(table_name, full_schema),
                documents="\n".join(doc_retriever(table_name)[:3]),
                existing_ontology="\n".join(ontology_processor(table_name)),
            )
            if response:
                core += parse_llm_ontology(response, core)
                print(f"   OK — total classes: {len(list(core.subjects(RDF.type, OWL.Class)))}")
            else:
                print("   No LLM response — skipped")

        except Exception as e:
            import traceback; traceback.print_exc()

    print("\n7. Saving...")
    core.serialize(output_path, format="xml")
    print(f"\nDone! -> {output_path}  ({len(core)} triples)")

# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    run_semantic_enrichment()