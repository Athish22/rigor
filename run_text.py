"""
RIGOR text mode runner: a .txt file (or folder of documents) -> OWL ontology + knowledge graph,
with a usage report (tokens, cost, time).

    set NEBIUS_API_KEY=...            (PowerShell: $env:NEBIUS_API_KEY="...")
    python run_text.py --input my_case.txt
    python run_text.py --input my_case.txt --model deepseek-ai/DeepSeek-R1-0528
    python run_text.py --input my_case.txt --price-in 0.15 --price-out 0.60   # price per 1M tokens
    python run_text.py --input my_case.txt --skip-extract   # reuse a (hand-edited) pseudo_schema.json

Outputs go to output/text/<input name>/:
    pseudo_schema.json     extracted concepts/attributes/relations (+ _meta: is_a, definitions, evidence) - editable
    extraction.json        text chunks, grounded instances, rejected items
    enriched_ontology.owl  final ontology (RDF/XML)
    kg.ttl, kg_report.json knowledge graph + validation
    usage_report.md/.json  tokens, cost and time per stage and per LLM role
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from app import PROVIDERS, OpenRouterLLM
from text_app import run_text_enrichment
from text_extraction import run_extraction
from text_to_kg import run_text_to_kg
from usage import TRACKER, load_prices, render_markdown

DEFAULT_NEBIUS_MODEL = "openai/gpt-oss-120b"


def main() -> None:
    ap = argparse.ArgumentParser(description="RIGOR text mode")
    ap.add_argument("--input", "--corpus", dest="input", required=True,
                    help=".txt file (also .md/.docx/.pdf) or a folder of documents")
    ap.add_argument("--out", default=None, help="output folder (default: output/text/<input name>)")
    ap.add_argument("--provider", default="nebius", choices=sorted(PROVIDERS))
    ap.add_argument("--model", default=None, help=f"model id (default for nebius: {DEFAULT_NEBIUS_MODEL})")
    ap.add_argument("--prices", default="prices.json", help="price table: model -> USD per 1M input/output tokens")
    ap.add_argument("--price-in", type=float, default=None, help="override: USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=None, help="override: USD per 1M output tokens")
    ap.add_argument("--external-ontologies", default="external_ontologies_none",
                    help="folder of reference ontologies for alignment hints (optional)")
    ap.add_argument("--core-owl", default="core_ontology/core.owl", help="optional seed ontology (RDF/XML)")
    ap.add_argument("--chunk-chars", type=int, default=1500)
    ap.add_argument("--min-support", type=int, default=1, help="min number of chunks mentioning a concept")
    ap.add_argument("--no-embed-merge", action="store_true", help="merge duplicate names by fuzzy match only")
    ap.add_argument("--no-recall-pass", action="store_true",
                    help="skip the second extraction call per chunk that looks for missed facts (cheaper, lower recall)")
    ap.add_argument("--skip-extract", action="store_true", help="reuse existing pseudo_schema.json/extraction.json")
    ap.add_argument("--skip-ontology", action="store_true", help="reuse existing enriched_ontology.owl")
    ap.add_argument("--skip-kg", action="store_true")
    ap.add_argument("--gen-llm", action="store_true", help="also use a Gen-LLM before the Judge (more calls)")
    ap.add_argument("--kg-llm", action="store_true", help="extra ontology-guided LLM pass for KG instances")
    ap.add_argument("--no-judge", action="store_true", help="no LLM after extraction (deterministic ontology)")
    ap.add_argument("--reify", action="store_true", help="add per-triple provenance via rdf:Statement")
    args = ap.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        raise SystemExit(f"Input not found: {inp}")
    out_dir = Path(args.out) if args.out else Path("output") / "text" / (inp.stem if inp.is_file() else inp.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = args.model or (DEFAULT_NEBIUS_MODEL if args.provider == "nebius" else "anthropic/claude-opus-4-6")
    key_env = PROVIDERS[args.provider]["key_env"]
    api_key = os.getenv(key_env)
    client = OpenRouterLLM(api_key, model=model, provider=args.provider) if api_key else None
    if client is None:
        print(f"{key_env} not set: deterministic mode (cached extractions only, no Judge, no LLM KG pass)")
    else:
        print(f"Provider: {args.provider} | model: {model}")

    prices = load_prices(args.prices)
    if args.price_in is not None or args.price_out is not None:
        base = prices.get(model, {})
        prices[model] = {"input": args.price_in if args.price_in is not None else base.get("input"),
                         "output": args.price_out if args.price_out is not None else base.get("output")}

    t_start = time.perf_counter()
    schema_path, extraction_path = out_dir / "pseudo_schema.json", out_dir / "extraction.json"
    if not args.skip_extract:
        with TRACKER.stage("1 extraction"):
            schema_path, extraction_path = run_extraction(
                inp, out_dir, client,
                max_chars=args.chunk_chars, min_support=args.min_support, use_embeddings=not args.no_embed_merge,
                recall_pass=not args.no_recall_pass,
            )

    onto_path = out_dir / "enriched_ontology.owl"
    if not args.skip_ontology:
        with TRACKER.stage("2 ontology (judge)"):
            onto_path = run_text_enrichment(
                schema_path, extraction_path, inp, out_dir,
                model=model,
                use_llm=client is not None and not args.no_judge,
                use_gen_llm=args.gen_llm,
                ontology_path=args.external_ontologies,
                core_owl_path=args.core_owl,
                llm_client=client,
            )

    if not args.skip_kg:
        with TRACKER.stage("3 knowledge graph"):
            run_text_to_kg(onto_path, extraction_path, out_dir, client=client, use_kg_llm=args.kg_llm, reify=args.reify)

    rep = TRACKER.write_report(out_dir, prices, args.provider)
    print("\n" + "=" * 70)
    print(render_markdown(rep))
    print(f"Total run time: {time.perf_counter() - t_start:.1f}s")
    print(f"Report -> {out_dir / 'usage_report.md'}")


if __name__ == "__main__":
    main()
