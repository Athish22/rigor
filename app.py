from main import *
import datetime
from rdflib import Graph, Namespace, URIRef, Literal, RDF, RDFS, OWL, XSD
from rdflib.util import guess_format
import re
import torch
from typing import Dict, List, Generator
from owlready2 import Ontology, get_ontology, Thing, DataProperty, ObjectProperty, destroy_entity
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, MistralForCausalLM
from langchain_huggingface import HuggingFacePipeline
from main import load_schema_from_json, create_document_retriever, create_ontology_processor
from huggingface_hub import login
from itertools import chain
login("Huggingface_API_code")

def prompt_llm(schema: Dict, document_retriever, ontology_processor, llm):
    """Iterative RAG process for ontology development"""
    # Initialize core ontology
    core_ontology = Graph()
    core_ontology.parse("path_to_core_ontology", format="xml")

    core_ontology.bind("owl", OWL)
    core_ontology.bind("xsd", XSD)
    core_ontology.bind("", Namespace("http://example.org/ontology#"))
    
    # Traverse schema with foreign-key guided traversal
    traversal_gen = traverse_database_schema(schema)
    
    for schema_context in traversal_gen:
        current_table = schema_context["current_table"]
        
        # 1. RAG Retrieval using table name as query
        relevant_docs = document_retriever(current_table)
        existing_ontology_knowledge = ontology_processor(current_table)
        
        # 2. Prepare LLM input
        schema_prompt = format_schema_prompt(schema_context, schema)
        llm_input = {
            "table_name": current_table,
            "schema_context": schema_prompt,
            "documents": "\n".join(relevant_docs),
            "existing_ontology": "\n".join(existing_ontology_knowledge)
        }
        temp_graph = Graph()
        temp_graph.namespace_manager = core_ontology.namespace_manager
        
        # 3. Generate new ontology elements with LLM
        llm_response = llm.generate(llm_input)
        
        # 4. Build/update core ontology
        temp_graph = parse_llm_ontology(
            llm_output=llm_response,
            core_graph=core_ontology
        )

        core_ontology += temp_graph

        # 5. Track progress
        print(f"Processed {current_table}")
        print(f"Remaining tables: {len(schema_context['schema_snapshot'])}")
        print(f"Core_Ontology size: {len(list(core_ontology.subjects(RDF.type, OWL.Class)))} classes\n")
        print(f"New_Ontology size: {len(list(temp_graph.subjects(RDF.type, OWL.Class)))} classes\n")
        
    
    return core_ontology

def clean_llm_output(llm_output: str) -> str:
    cleaned_lines = []
    for line in llm_output.split('\n'):
        line = line.strip()
        if not line:
            continue
        if any(line.lower().startswith(x) for x in ["class:", "dataproperty:", "objectproperty:", "annotations:"]):
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def parse_llm_ontology(llm_output: str, core_graph: Graph) -> Graph:
    """Convert LLM output to RDFLib graph and merge with core ontology"""
    temp_graph = Graph()
    temp_graph.namespace_manager = core_graph.namespace_manager  
    
    # Define common namespaces
    owl = Namespace("http://www.w3.org/2002/07/owl#")
    xsd = Namespace("http://www.w3.org/2001/XMLSchema#")
    base = Namespace("http://example.org/ontology#")
    prov = Namespace("http://www.w3.org/ns/prov#")
    
    # Extended XSD type mapping
    XSD_TYPES = {
        'string': XSD.string,
        'integer': XSD.integer,
        'float': XSD.float,
        'boolean': XSD.boolean,
        'datetime': XSD.dateTime,
        'date': XSD.date,
        'time': XSD.time
    }

    current_element = None 

    for line in llm_output.split('\n'):
        line = line.strip()
        if not line or line.startswith(('[', '###')):
            continue
            
        try:
            # Class declaration
            if line.lower().startswith('class:'):
                class_name = line.split(':', 1)[1].strip()
                class_uri = base[class_name]
                temp_graph.add((class_uri, RDF.type, OWL.Class))
                current_element = class_uri
                
            # DataProperty declaration
            elif line.lower().startswith('dataproperty:'):
                parts = re.split(r'\s+', line[len('dataproperty:'):].strip())
                prop_name = parts[0]
                domain_class = parts[parts.index('domain')+1]
                range_type = parts[parts.index('range')+1].lower()
                
                prop_uri = base[prop_name]
                domain_uri = base[domain_class]
                
                # Add property declaration
                temp_graph.add((prop_uri, RDF.type, OWL.DatatypeProperty))
                temp_graph.add((prop_uri, RDFS.domain, domain_uri))
                temp_graph.add((prop_uri, RDFS.range, XSD_TYPES.get(range_type, XSD.string)))
                current_element = prop_uri
                
            # ObjectProperty declaration
            elif line.lower().startswith('objectproperty:'):
                parts = re.split(r'\s+', line[len('objectproperty:'):].strip())
                prop_name = parts[0]
                domain_class = parts[parts.index('domain')+1]
                range_class = parts[parts.index('range')+1]
                
                prop_uri = base[prop_name]
                domain_uri = base[domain_class]
                range_uri = base[range_class]
                
                # Add property declaration
                temp_graph.add((prop_uri, RDF.type, OWL.ObjectProperty))
                temp_graph.add((prop_uri, RDFS.domain, domain_uri))
                temp_graph.add((prop_uri, RDFS.range, range_uri))
                current_element = prop_uri
                
            # Provenance handling
            elif 'prov:wasderivedfrom' in line.lower():
                if current_element:
                    prov_uri = re.search(r'<(.*?)>', line)
                    if prov_uri:
                        temp_graph.add((current_element, prov.wasDerivedFrom, URIRef(prov_uri.group(1))))
                    else:
                        print("NO VALID PROVENANCE URI FOUND")
                else:
                    print("NO CURRENT ELEMENT FOR PROVENANCE")
                
        except Exception as e:
            print(f"Skipped line: {line} | Error: {str(e)}")
            continue
    
    # Merge the temporary graph into core ontology
    core_graph += temp_graph
    
    print(f"Merged ontology stats:")
    print(f" - Classes: {len(list(core_graph.subjects(RDF.type, OWL.Class)))}")
    print(f" - DataProperties: {len(list(core_graph.subjects(RDF.type, OWL.DatatypeProperty)))}")
    print(f" - ObjectProperties: {len(list(core_graph.subjects(RDF.type, OWL.ObjectProperty)))}\n")
    
    return core_graph

# 1. Initialize Hugging Face model
def setup_huggingface_model(model_name="meta-llama/Llama-3.1-8B-Instruct"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    hf_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        max_new_tokens=1000, 
        do_sample=True,
        temperature=0.7
    )
    
    return HuggingFacePipeline(pipeline=hf_pipeline)

# 2. Custom LLM wrapper for ontology generation
class OntologyLLM:
    def __init__(self, hf_pipeline):
        self.pipeline = hf_pipeline
    
    def generate(self, input_data: Dict) -> str:
        prompt = self._format_ontology_prompt(input_data)
        response = self.pipeline(prompt)
        response = response.replace(prompt, "").strip()
        response = clean_llm_output(response)
        return response
    
    def _format_ontology_prompt(self, data: Dict) -> str:
        return f"""Generate ontology elements with provenence annotations for database table '{data['table_name']}' based on:
        
[CONTEXT]
### Database Schema of the database
{data['schema_context']}

### Take semantics from the Relevant Documents
{data['documents']}

### Take semantics from the Existing Ontology Knowledge
{data['existing_ontology']}

[INSTRUCTIONS]
1. Output RDF triples ONLY
2. Include these elements:
   - Classes (subclass of Thing)
   - Data properties with domain/range
   - Object properties with domain/range
3. Use only one rdfs:domain and one rdfs:range per property. If multiple options exist, select the most general or create a shared superclass.
4. Do not create a property named "is". Use rdf:type for instance membership, rdfs:subClassOf for class hierarchies, and owl:sameAs for instance equality.
5. Table with ≥1 non-FK or >2 cols → owl:Class
Exactly 2 FKs column to different tables → owl:ObjectProperty + inverse linking two tables
6. Table with ≥1 non-FK or >2 cols → owl:Class
Exactly 2 FKs column to different tables → owl:ObjectProperty + inverse linking two tables
7. Each FK column → owl:ObjectProperty (domain = source table's class, range = referenced table's class). Never map FK as datatype under same IRI; if raw value needed, add separate owl:DatatypeProperty.
8. Self-FK → owl:ObjectProperty (domain = range = same class).
9. PK = FK → declare class rdfs:subClassOf referenced class (subclassing is transitive).
10. All owl:ObjectProperty/owl:DatatypeProperty must have both rdfs:domain and rdfs:range.
11. Do not create classes for two-FK tables with no extra columns.
12. Avoid vague labels (e.g., has, relatedTo); use clear, domain-specific names.
If multiple ontology candidates match, select via RAG (embedding similarity + relational context).
13. Do not set domain = range for an object property unless the FK is self-referencing
14. The subclass hierarchy must be acyclic.
15. Do not leave any property without both rdfs:domain and rdfs:range.
16. Do not map multi-valued or comma-separated fields; normalize into separate tables/classes first
17. Define one owl:ObjectProperty and use owl:inverseOf rather than two separate properties
18. NOT NULL → owl:minCardinality 1.
UNIQUE/PK → owl:FunctionalProperty (object) or owl:InverseFunctionalProperty (datatype).
Otherwise, no cardinality restriction
19. If a two-FK table has additional non-FK attributes, map it as an owl:Class and link FK-referenced tables via object properties
20. Split multi-concept tables (e.g., Customer_Order_Product) into distinct classes and relationships.
21. CHECK/ENUM → owl:oneOf or OWL restriction.
22. For FK chains (A → B → C), optionally add owl:propertyChainAxiom to infer A → C.
23. If no matching ontology class exists, define a proxy db_<TableName> and flag for review.
24. Model history/audit tables as event classes with timestamp datatype properties and participant object properties.
25. Tag unmapped but recurring columns/structures as candidates for ontology extension.
26. Use rdfs:isDefinedBy to link each class/property to its source table/column/FK.
27. Each class/property must explicitly reference its source table, column, or FK; omission = mapping failure
28. Use this format example:
----------------------------------------
Class: {data['table_name']} 
Annotations: prov:wasDerivedFrom <http://example.org/provenance/{data['table_name']}>
DataProperty: has_column_name domain {data['table_name']} range string
Annotations: prov:wasDerivedFrom <http://example.org/provenance/{data['table_name']}/column_name>
ObjectProperty: relates_to_table domain {data['table_name']} range RelatedTable
Annotations: prov:wasDerivedFrom <http://example.org/provenance/{data['table_name']}/fk_column>
----------------------------------------
Only output Manchester Syntax and nothing else.

[OUTPUT]
""" 
    
# 3. Full execution pipeline
def run_full_pipeline(schema_path: str, docs_path: str, ontology_path: str):
    # Load components
    schema = load_schema_from_json(schema_path)
    doc_retriever = create_document_retriever(docs_path)
    ontology_proc = create_ontology_processor(ontology_path)
    
    # Initialize models
    hf_pipe = setup_huggingface_model()
    llm = OntologyLLM(hf_pipe)
    
    # Run iterative process
    final_ontology = prompt_llm(
        schema=schema,
        document_retriever=doc_retriever,
        ontology_processor=ontology_proc,
        llm=llm
    )
    
    # Save results
    final_ontology.serialize("llama_icu.owl", format="xml")
    print("Ontology generation complete!")

# 4. Example execution
if __name__ == "__main__":
    run_full_pipeline(
        schema_path="path_to_schema",
        docs_path="path_to_documents",
        ontology_path="path_to_ontology"
    ) 