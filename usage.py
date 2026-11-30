"""
LLM usage, cost and time tracking for RIGOR runs.

Every LLM call made through app.OpenRouterLLM is recorded here with:
  stage (extraction / ontology / kg), role (extractor / judge / gen / kg), model,
  input tokens, output tokens, latency, success/failure.
Token counts come from the API's `usage` field; if a provider omits it, tokens are
estimated (~4 chars per token) and the report marks them as estimated.

Cost = tokens x price per 1M tokens, from prices.json (model -> {"input": $, "output": $})
or from --price-in / --price-out. Unknown prices are reported as unknown, never guessed.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class CallRecord:
    stage: str
    role: str
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float
    ok: bool
    estimated: bool = False


@dataclass
class UsageTracker:
    calls: List[CallRecord] = field(default_factory=list)
    stage_seconds: Dict[str, float] = field(default_factory=dict)
    current_stage: str = "other"
    started: float = field(default_factory=time.perf_counter)

    def record(self, **kw: Any) -> None:
        self.calls.append(CallRecord(stage=self.current_stage, **kw))

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        prev, self.current_stage = self.current_stage, name
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.stage_seconds[name] = self.stage_seconds.get(name, 0.0) + time.perf_counter() - t0
            self.current_stage = prev

    # ---------- report ----------
    def build_report(self, prices: Dict[str, Dict[str, float]], provider: str) -> Dict[str, Any]:
        def cost(model: str, tin: int, tout: int) -> Optional[float]:
            p = prices.get(model)
            if not p or p.get("input") is None or p.get("output") is None:
                return None
            return tin / 1e6 * float(p["input"]) + tout / 1e6 * float(p["output"])

        def summarize(records: List[CallRecord]) -> Dict[str, Any]:
            tin = sum(r.input_tokens for r in records)
            tout = sum(r.output_tokens for r in records)
            costs = [cost(r.model, r.input_tokens, r.output_tokens) for r in records]
            known = [c for c in costs if c is not None]
            return {
                "calls": len(records),
                "failed_calls": sum(not r.ok for r in records),
                "input_tokens": tin,
                "output_tokens": tout,
                "total_tokens": tin + tout,
                "cost_usd": round(sum(known), 6) if len(known) == len(costs) else None,
                "cost_usd_known_part": round(sum(known), 6),
                "llm_seconds": round(sum(r.seconds for r in records), 2),
                "tokens_estimated": any(r.estimated for r in records),
            }

        by_stage: Dict[str, Any] = {}
        for st in dict.fromkeys([*self.stage_seconds, *(r.stage for r in self.calls)]):
            recs = [r for r in self.calls if r.stage == st]
            by_stage[st] = {**summarize(recs), "wall_seconds": round(self.stage_seconds.get(st, 0.0), 2)}
        by_role = {role: summarize([r for r in self.calls if r.role == role])
                   for role in dict.fromkeys(r.role for r in self.calls)}
        models = sorted({r.model for r in self.calls})
        return {
            "provider": provider,
            "models": models,
            "prices_per_1M_tokens": {m: prices.get(m) for m in models},
            "total": {**summarize(self.calls), "wall_seconds": round(time.perf_counter() - self.started, 2)},
            "by_stage": by_stage,
            "by_role": by_role,
        }

    def write_report(self, out_dir: Path, prices: Dict[str, Dict[str, float]], provider: str) -> Dict[str, Any]:
        rep = self.build_report(prices, provider)
        out_dir = Path(out_dir)
        (out_dir / "usage_report.json").write_text(
            json.dumps({**rep, "calls": [asdict(c) for c in self.calls]}, indent=2), encoding="utf-8")
        (out_dir / "usage_report.md").write_text(render_markdown(rep), encoding="utf-8")
        return rep


def _money(v: Optional[float]) -> str:
    return "unknown (set price)" if v is None else f"${v:.4f}"


def _dur(s: float) -> str:
    m, sec = divmod(int(round(s)), 60)
    return f"{m}m {sec:02d}s" if m else f"{s:.1f}s"


def render_markdown(rep: Dict[str, Any]) -> str:
    t = rep["total"]
    lines = [
        "# RIGOR run: usage report",
        "",
        f"- Provider: **{rep['provider']}**",
        f"- Model(s): {', '.join(rep['models']) or 'none (no LLM calls)'}",
        f"- Prices per 1M tokens: " + (", ".join(
            f"{m}: in ${p['input']} / out ${p['output']}" if p else f"{m}: not set"
            for m, p in rep["prices_per_1M_tokens"].items()) or "n/a"),
        "",
        f"**Total: {_money(t['cost_usd'])} | {t['total_tokens']:,} tokens "
        f"({t['input_tokens']:,} in / {t['output_tokens']:,} out) | {t['calls']} calls | wall time {_dur(t['wall_seconds'])}**",
    ]
    if t["tokens_estimated"]:
        lines.append("\n_Some token counts were estimated because the API returned no usage data._")
    if t["failed_calls"]:
        lines.append(f"\n_{t['failed_calls']} call(s) failed after retries._")
    lines += ["", "## By stage", "",
              "| Stage | Calls | Input tok | Output tok | Cost | LLM time | Wall time |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for st, s in rep["by_stage"].items():
        lines.append(f"| {st} | {s['calls']} | {s['input_tokens']:,} | {s['output_tokens']:,} | "
                     f"{_money(s['cost_usd'])} | {_dur(s['llm_seconds'])} | {_dur(s['wall_seconds'])} |")
    lines += ["", "## By LLM role", "",
              "| Role | Calls | Input tok | Output tok | Cost | LLM time |",
              "|---|---:|---:|---:|---:|---:|"]
    for role, s in rep["by_role"].items():
        lines.append(f"| {role} | {s['calls']} | {s['input_tokens']:,} | {s['output_tokens']:,} | "
                     f"{_money(s['cost_usd'])} | {_dur(s['llm_seconds'])} |")
    lines.append("")
    return "\n".join(lines)


def load_prices(path: Path | str) -> Dict[str, Dict[str, float]]:
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_") and isinstance(v, dict)}


TRACKER = UsageTracker()
