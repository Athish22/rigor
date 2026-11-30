"""
Run SDM (KumoTabular) on every dataset in sdm_walkthrough/datasets/ and build the
interactive page sdm_walkthrough/web/sdm_explorer.html (inputs + outputs only).

  1. for each <name>.csv + <name>.json: split rows into labelled context / query
  2. fit (in-context) + predict with KumoTabular
  3. store input rows, predictions, truth and metrics in results.json
  4. inject results.json into web/template.html -> web/sdm_explorer.html

Run:  .venv-sdm\\Scripts\\python sdm_walkthrough\\build_web_results.py [--only name1,name2]
Env:  SDM_SIZE=small|medium|large (default small)
"""
import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sdm

HERE = Path(__file__).resolve().parent
DATASETS = HERE / "datasets"
WEB = HERE / "web"
SIZE = os.environ.get("SDM_SIZE", "small")
SEED = 0
E = 2
N_CONTEXT_SHOWN = 15


def clean(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        if math.isnan(v):
            return None
        return float(f"{v:.4g}") if abs(v) < 1e6 else round(float(v))
    return v


def rows(df):
    return [[clean(v) for v in r] for r in df.itertuples(index=False, name=None)]


def split(df, meta):
    n_ctx, n_q = meta.get("n_context", 1000), meta.get("n_query", 400)
    shuffled = df.sample(frac=1.0, random_state=SEED)
    if meta["task"] == "classification":
        frac = min(n_ctx / len(df), 0.9)
        ctx = shuffled.groupby(meta["target"], group_keys=False).sample(frac=frac, random_state=SEED)
    else:
        ctx = shuffled.iloc[:min(n_ctx, int(len(df) * 0.9))]
    rest = shuffled.drop(ctx.index)
    qry = rest.iloc[:n_q]
    return ctx, qry


_models = {}


def get_model(task, device):
    if task not in _models:
        print(f"  loading KumoTabular {SIZE} ({task})")
        _models[task] = sdm.models.KumoTabular(task=task, size=SIZE, device=device)
    return _models[task]


def run_dataset(name, device):
    meta = json.loads((DATASETS / f"{name}.json").read_text(encoding="utf-8"))
    df = pd.read_csv(DATASETS / f"{name}.csv")
    target, task = meta["target"], meta["task"]
    display = [c for c in meta.get("display_only", []) if c in df.columns]
    features = [c for c in df.columns if c != target and c not in display]
    ctx, qry = split(df, meta)

    overrides = {target: "categorical" if task == "classification" else "numerical"}
    stypes = sdm.infer_stypes(df[features + [target]], overrides=overrides)
    t_ctx = sdm.TableTensor.from_pandas(ctx[features + [target]].reset_index(drop=True), stypes=stypes, device=device)
    t_qry = sdm.TableTensor.from_pandas(qry[features].reset_index(drop=True),
                                        stypes={c: stypes[c] for c in features}, device=device)

    model = get_model(task, device)
    t0 = time.perf_counter()
    model.fit(x=t_ctx.drop_columns(target), y=t_ctx[:, target], num_estimators=E,
              generator=torch.Generator().manual_seed(SEED))
    out = model.predict(t_qry)
    model.clear()
    secs = time.perf_counter() - t0

    cols = list(out.columns[sdm.Stype.numerical])
    values = out.numerical.float().cpu().numpy()
    truth = qry[target].tolist()
    res = {
        "id": name, "title": meta.get("title", name), "description": meta.get("description", ""),
        "source": meta.get("source", ""), "task": task, "target": target,
        "features": features, "display_only": display,
        "stypes": {c: str(stypes[c]).split(".")[-1] for c in features},
        "n_rows": len(df), "n_context": len(ctx), "n_query": len(qry),
        "seconds": round(secs, 1),
        "context": {"columns": display + features + [target],
                    "rows": rows(ctx[display + features + [target]].head(N_CONTEXT_SHOWN))},
        "query": {"columns": display + features, "rows": rows(qry[display + features]),
                  "truth": [clean(v) for v in truth]},
    }

    if task == "classification":
        pred_idx = values.argmax(-1)
        pred = [cols[i] for i in pred_idx]
        acc = float(np.mean([p == str(t) for p, t in zip(pred, truth)]))
        majority = ctx[target].value_counts().index[0]
        base = float(np.mean([str(t) == str(majority) for t in truth]))
        res["classes"] = cols
        res["query"]["pred"] = pred
        res["query"]["probs"] = [[round(float(p), 4) for p in row] for row in values]
        res["metrics"] = {"accuracy": round(acc, 4), "baseline": round(base, 4), "baseline_label": str(majority)}
        print(f"  {name}: accuracy {acc:.3f} (majority '{majority}' {base:.3f}) in {secs:.1f}s")
    else:
        def q(level):
            key = f"q{level:03d}"
            return values[:, cols.index(key)] if key in cols else values[:, int(len(cols) * level / 1000)]
        lo, med, hi = q(100), q(500), q(900)
        y = np.asarray(truth, dtype=float)
        mae = float(np.mean(np.abs(med - y)))
        base_mae = float(np.mean(np.abs(ctx[target].mean() - y)))
        r2 = float(1 - np.sum((med - y) ** 2) / np.sum((y - y.mean()) ** 2))
        cover = float(np.mean((y >= lo) & (y <= hi)))
        res["query"]["pred"] = [clean(v) for v in med]
        res["query"]["lo"] = [clean(v) for v in lo]
        res["query"]["hi"] = [clean(v) for v in hi]
        res["range"] = [clean(float(df[target].min())), clean(float(df[target].max()))]
        res["metrics"] = {"mae": round(mae, 3), "baseline_mae": round(base_mae, 3), "r2": round(r2, 3),
                          "coverage80": round(cover, 3)}
        print(f"  {name}: MAE {mae:.2f} (mean-baseline {base_mae:.2f}), R2 {r2:.3f}, "
              f"80% interval coverage {cover:.2f} in {secs:.1f}s")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated dataset names")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = sorted(p.stem for p in DATASETS.glob("*.csv") if (DATASETS / f"{p.stem}.json").exists())
    order = ["breast_cancer", "wine", "diabetes", "chinook_track_genre", "chinook_track_length"]
    names = [n for n in order if n in names] + [n for n in names if n not in order]
    if args.only:
        keep = set(args.only.split(","))
        names = [n for n in names if n in keep]
    print(f"datasets: {names}  (device {device}, KumoTabular {SIZE})")
    results = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "sdm_version": getattr(sdm, "__version__", "?"), "model": f"KumoTabular ({SIZE})",
        "device": str(device), "ensemble": E, "seed": SEED,
        "datasets": [run_dataset(n, device) for n in names],
    }
    WEB.mkdir(exist_ok=True)
    (WEB / "results.json").write_text(json.dumps(results), encoding="utf-8")
    template = (WEB / "template.html").read_text(encoding="utf-8")
    payload = json.dumps(results, separators=(",", ":")).replace("</", "<\\/")
    html = template.replace("/*__RESULTS__*/null", payload)
    (WEB / "sdm_explorer.html").write_text(html, encoding="utf-8")
    print(f"wrote {WEB / 'sdm_explorer.html'} ({len(html) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
