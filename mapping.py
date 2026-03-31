"""
    Set INPUT_JSON and OUTPUT_FILE below, then:
        python mapping.py
"""

import json
from datetime import datetime, timezone
from pathlib import Path

# =========================================================
# CONFIGURE THESE
# =========================================================

INPUT_JSON   = r"C:\\Users\\athis\\Desktop\\RAGA\\RIGOR Framework\\sql_schema\\schema_rd.json"
OUTPUT_FILE  = "./output_mapping.owl"
ONTOLOGY_IRI = "http://example.org/ontology"

# =========================================================
# SQL TO XSD TYPE MAP
# =========================================================

SQL_TO_XSD = {
    "INTEGER":   "xsd:integer",
    "INT":       "xsd:integer",
    "SMALLINT":  "xsd:integer",
    "BIGINT":    "xsd:integer",
    "TINYINT":   "xsd:boolean",   
    "BOOLEAN":   "xsd:boolean",
    "BOOL":      "xsd:boolean",
    "FLOAT":     "xsd:float",
    "DOUBLE":    "xsd:double",
    "DECIMAL":   "xsd:decimal",
    "NUMERIC":   "xsd:decimal",
    "TEXT":      "xsd:string",
    "VARCHAR":   "xsd:string",
    "CHAR":      "xsd:string",
    "CLOB":      "xsd:string",
    "TIMESTAMP": "xsd:dateTime",
    "DATETIME":  "xsd:dateTime",
    "DATE":      "xsd:date",
    "TIME":      "xsd:time",
    "BLOB":      "xsd:base64Binary",
}

def get_xsd_type(sql_type):
    base = str(sql_type).upper().split("(")[0].strip()
    return SQL_TO_XSD.get(base, "xsd:string")

def to_class_name(table_name):
    """'patient_data' -> 'PatientData'"""
    return "".join(part.capitalize() for part in table_name.split("_"))

# =========================================================
# SCHEMA PARSING
# =========================================================

def parse_table(table_name, table_value):
    """
    Returns:
        columns     : { col_name: sql_type_string }
        foreign_keys: { col_name: (referenced_table, referenced_col) }
    """
    columns      = {}
    foreign_keys = {}

    # --- Detect format ---
    if "columns" in table_value and isinstance(table_value["columns"], dict):
        # Format B: nested with explicit foreign_keys list
        columns = table_value["columns"]

        for fk in table_value.get("foreign_keys", []):
            col        = fk.get("column")
            ref_table  = fk.get("references_table")
            ref_col    = fk.get("references_column")
            if col and ref_table and ref_col:
                foreign_keys[col] = (ref_table, ref_col)
    else:
        columns = table_value

    return columns, foreign_keys

def detect_primary_key(table_name, columns):
    """
    Detect PK from column names:
      1. 'id'
      2. '<table>_id'
      3. '<table_singularized>_id'
      4. First INTEGER column
      5. First column (fallback)
    """
    col_names = list(columns.keys())

    if "id" in col_names:
        return "id"

    for candidate in [f"{table_name}_id", f"{table_name.rstrip('s')}_id"]:
        if candidate in col_names:
            return candidate

    for col, dtype in columns.items():
        if get_xsd_type(dtype) == "xsd:integer":
            return col

    return col_names[0]

def infer_foreign_keys(table_name, columns, all_table_names, pk_index):
    """
    Fallback FK inference for Format A schemas (no explicit FK list).
    Uses naming convention rules only.
    """
    own_pk = pk_index[table_name]
    fks = {}

    for col, dtype in columns.items():
        if str(dtype).upper() == "TINYINT":
            continue
        if get_xsd_type(dtype) != "xsd:integer":
            continue
        if col == own_pk:
            continue

        parent_table = None

        if col.endswith("_id"):
            base = col[:-3]
            if base in all_table_names and base != table_name:
                parent_table = base

        if parent_table is None and col.endswith("id") and not col.endswith("_id"):
            base = col[:-2]
            if base in all_table_names and base != table_name:
                parent_table = base

        if parent_table is None and col in all_table_names and col != table_name:
            parent_table = col

        if parent_table:
            fks[col] = (parent_table, pk_index.get(parent_table, f"{parent_table}_id"))

    return fks

# =========================================================
# GENERATE MANCHESTER SYNTAX
# =========================================================

def generate_manchester(schema, ontology_iri):
    timestamp = datetime.now(timezone.utc).isoformat()

    parsed = {}
    for table_name, table_value in schema.items():
        columns, fks = parse_table(table_name, table_value)
        parsed[table_name] = {"columns": columns, "fks": fks}

    pk_index = {
        t: detect_primary_key(t, parsed[t]["columns"])
        for t in parsed
    }

    all_table_names = set(parsed.keys())
    for table_name, data in parsed.items():
        if not data["fks"]:
            data["fks"] = infer_foreign_keys(
                table_name, data["columns"], all_table_names, pk_index
            )

    lines = []

    lines += [
        "Prefix: xsd:  <http://www.w3.org/2001/XMLSchema#>",
        "Prefix: prov: <http://www.w3.org/ns/prov#>",
        "Prefix: owl:  <http://www.w3.org/2002/07/owl#>",
        "",
        f"Ontology: <{ontology_iri}>",
        "",
        "Annotations:",
        f'    prov:generatedAtTime "{timestamp}"^^xsd:dateTime,',
        "    prov:wasGeneratedBy :DirectMappingActivity",
        "",
    ]

    for table_name, data in parsed.items():
        class_name = to_class_name(table_name)
        columns    = data["columns"]
        fks        = data["fks"]  
        pk         = pk_index[table_name]

        lines.append(f"Class: {class_name}")
        lines.append(f"    HasKey: {pk}")
        lines.append("")

        for col, (ref_table, ref_col) in fks.items():
            prop_name   = f"has{to_class_name(ref_table)}"
            range_class = to_class_name(ref_table)
            lines.append(f"ObjectProperty: {prop_name}")
            lines.append(f"    Domain: {class_name}")
            lines.append(f"    Range:  {range_class}")
            lines.append("")

        for col, dtype in columns.items():
            if col == pk:
                continue
            if col in fks:
                continue
            lines.append(f"DataProperty: {col}")
            lines.append(f"    Domain: {class_name}")
            lines.append(f"    Range:  {get_xsd_type(dtype)}")
            lines.append("")

    lines += [
        "Individual: DirectMappingActivity",
        "    Types: prov:Activity",
        "    Facts:",
        "        prov:used SchemaJSON,",
        "        prov:wasAssociatedWith OntologyGeneratorScript",
        "",
        "Individual: SchemaJSON",
        "    Types: prov:Entity",
        "",
        "Individual: OntologyGeneratorScript",
        "    Types: prov:SoftwareAgent",
        "",
    ]

    return "\n".join(lines)

# =========================================================
# SUMMARY
# =========================================================

def print_summary(schema):
    parsed = {}
    for table_name, table_value in schema.items():
        columns, fks = parse_table(table_name, table_value)
        parsed[table_name] = {"columns": columns, "fks": fks}

    pk_index = {t: detect_primary_key(t, parsed[t]["columns"]) for t in parsed}
    all_table_names = set(parsed.keys())

    for table_name, data in parsed.items():
        if not data["fks"]:
            data["fks"] = infer_foreign_keys(
                table_name, data["columns"], all_table_names, pk_index
            )

    total_obj  = sum(len(d["fks"]) for d in parsed.values())
    total_data = sum(
        len([c for c in d["columns"] if c != pk_index[t] and c not in d["fks"]])
        for t, d in parsed.items()
    )

    print("\n  Schema Analysis")
    print("  " + "=" * 60)
    for table_name, data in parsed.items():
        pk  = pk_index[table_name]
        fks = data["fks"]
        print(f"\n  Class : {to_class_name(table_name)}  (PK: {pk})")
        for col, (ref_table, ref_col) in fks.items():
            print(f"    ObjectProperty : has{to_class_name(ref_table)}"
                  f"  [{col} -> {ref_table}.{ref_col}]")
        n_data = len([c for c in data["columns"] if c != pk and c not in fks])
        print(f"    DataProperties : {n_data}")

    print(f"\n  Tables            : {len(parsed)}")
    print(f"  Object properties : {total_obj}")
    print(f"  Data properties   : {total_data}")
    print()

# =========================================================
# MAIN
# =========================================================

def main():
    input_path = Path(INPUT_JSON)

    if not input_path.exists():
        print(f"\n  ERROR: File not found:\n    {input_path}")
        print("  Please update INPUT_JSON at the top of this script.\n")
        return

    print(f"\n  Loading: {input_path.name}")
    with open(input_path, encoding="utf-8") as f:
        schema = json.load(f)
    print(f"  Tables found: {len(schema)}")

    print_summary(schema)

    owl_text = generate_manchester(schema, ONTOLOGY_IRI)

    output_path = Path(OUTPUT_FILE)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(owl_text)

    print(f"  Ontology written to: {output_path.resolve()}\n")


if __name__ == "__main__":
    main()