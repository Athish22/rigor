"""
Traced version of NVIDIA SDM's examples/tabular/quickstart.py.

Same data (scikit-learn breast cancer: 569 rows, 30 numerical features, binary target)
and same model (KumoTabular), but every hand-off between stages is printed:

  DataFrame -> infer_stypes -> TableTensor -> context/query split
  -> Recipe.features/target fitted on CONTEXT only (one copy per ensemble member)
  -> same transforms applied to QUERY
  -> in-context-learning transformer (no gradient training)
  -> raw per-member logits [E, R_query, C]
  -> Recipe.output (average members + softmax)
  -> TableTensor of class probabilities -> pandas

Run:  .venv-sdm\\Scripts\\python sdm_walkthrough\\01_quickstart_traced.py
Env:  SDM_SIZE=small|medium|large (default small: fastest on CPU)
"""
import copy
import os

import torch
from sklearn.datasets import load_breast_cancer

import sdm
import sdm.processing as sp
from sdm.processing.execution import RecipeExecution

from sdm_trace import note, pick_device, show_table, stage

SIZE = os.environ.get("SDM_SIZE", "small")
N_CONTEXT = 300
E = 2  # ensemble members (num_estimators)

device = pick_device()

# ---------------------------------------------------------------------------
stage(1, "Raw data: a pandas DataFrame")
df = load_breast_cancer(as_frame=True).frame
print(df.iloc[:4, [0, 1, 2, -1]])
note(f"shape {df.shape}; dtypes: {df.dtypes.value_counts().to_dict()}")
note(f"target balance: {df['target'].value_counts().to_dict()}  (0=malignant, 1=benign)")

# ---------------------------------------------------------------------------
stage(2, "Semantic types (stypes): how SDM will interpret each column")
stypes = sdm.infer_stypes(df, overrides={"target": "categorical"})
by_type = {}
for col, st in stypes.items():
    by_type.setdefault(str(st), []).append(col)
for st, cols in by_type.items():
    note(f"{st:<24} {len(cols):>2} columns, e.g. {cols[:3]}")
note("overriding target -> categorical makes this a CLASSIFICATION task")

# ---------------------------------------------------------------------------
stage(3, "TableTensor: typed, tensor-backed table (columns grouped by stype)")
table = sdm.TableTensor.from_pandas(df=df, stypes=stypes, device=device)
show_table(table, "table")

# ---------------------------------------------------------------------------
stage(4, "Split into labelled CONTEXT rows and unlabelled QUERY rows")
x_context = table[:N_CONTEXT].drop_columns("target")
y_context = table[:N_CONTEXT, "target"]
x_query = table[N_CONTEXT:].drop_columns("target")
y_true = table[N_CONTEXT:, "target"]
show_table(x_context, "x_context", rows=2)
show_table(y_context, "y_context", rows=4)
show_table(x_query, "x_query", rows=2)
note("there is no training set in the usual sense: the context rows ARE the 'training data',")
note("and they are fed to the model together with the queries at prediction time")

# ---------------------------------------------------------------------------
stage(5, "Recipe: preprocessing fitted on context, replayed on query (per ensemble member)")
recipe = sdm.models.KumoTabular.default_recipe()
print("  default recipe (abridged):")
print("   " + "\n   ".join(repr(recipe).splitlines()[:28]) + "\n   ...")
execu = RecipeExecution(copy.deepcopy(recipe))
gen = torch.Generator(device="cpu").manual_seed(0)
members = execu.fit_transform(x=x_context, y=y_context, related_tables=None, num_members=E, generator=gen)
queries = execu.transform(x=x_query, related_tables=None)
for i, (m, q) in enumerate(zip(members, queries)):
    print(f"\n  ensemble member {i}:")
    show_table(m.x, f"member{i}.x (context features after recipe)", rows=2)
    show_table(m.y, f"member{i}.y (context target after recipe)", rows=4)
    note(f"member{i} query features: {tuple(q.x.size())}")
note("each member gets a different random column shuffle / transform choice -> diversity for the ensemble")
note("all statistics (means, stds, quantiles) come from CONTEXT rows only; queries are just transformed")

# ---------------------------------------------------------------------------
stage(6, f"Load pretrained KumoTabular ({SIZE}) from Hugging Face 'nvidia/Kumo-Tabular'")
model = sdm.models.KumoTabular(task="classification", size=SIZE, device=device)
n_params = sum(p.numel() for p in model.parameters())
note(f"{n_params / 1e6:.1f}M parameters; tasks={list(model.models.keys())}")
note("first run downloads the checkpoint to ~/.cache/huggingface; later runs are offline")

# ---------------------------------------------------------------------------
stage(7, "Forward pass with output post-processing DISABLED: raw per-member logits")
raw_recipe = copy.deepcopy(recipe)
raw_recipe.output = sp.Identity()
raw = model(x_context=x_context, y_context=y_context, x_query=x_query,
            recipe=raw_recipe, num_estimators=E, generator=torch.Generator().manual_seed(0))
raw_t = raw.numerical if hasattr(raw, "numerical") else raw
note(f"raw output type={type(raw).__name__}, tensor shape {tuple(raw_t.shape)}  = [E members, R_query, classes]")
print("  first 3 query rows, every member:")
print("      " + str(raw_t[..., :3, :]).replace("\n", "\n      "))

# ---------------------------------------------------------------------------
stage(8, "fit() + predict(): the normal API (context cached as keys/values, no gradients)")
model.fit(x=x_context, y=y_context, num_estimators=E, generator=torch.Generator().manual_seed(0))
note("fit() ran the context through the network once and cached attention keys/values")
out = model.predict(x_query)
model.clear()
show_table(out, "out (after Recipe.output: average members + softmax)", rows=5)

# ---------------------------------------------------------------------------
stage(9, "Back to pandas and evaluation")
probs = out.to_pandas()
pred_idx = out.numerical.argmax(dim=-1)
classes = [int(c) if str(c).lstrip("-").isdigit() else c for c in out.columns[sdm.Stype.numerical]]
pred = torch.tensor([int(classes[i]) for i in pred_idx.tolist()])
truth_cats = y_true.categorical.categories[0]
truth = torch.tensor([int(truth_cats[c]) if hasattr(truth_cats, "__getitem__") else int(c)
                      for c in y_true.categorical.code.squeeze(-1).tolist()])
probs["predicted"] = pred.numpy()
probs["true"] = truth.numpy()
print(probs.head(8).to_string())
acc = (pred == truth).float().mean().item()
note(f"accuracy on {len(truth)} query rows: {acc:.3f}  (majority-class baseline "
     f"{max(truth.float().mean().item(), 1 - truth.float().mean().item()):.3f})")

# ---------------------------------------------------------------------------
stage(10, "Bonus: per-row embeddings captured from inside the model")
embeddings = []
head = model.models["classification"].icl_block.head
handle = head.register_forward_pre_hook(lambda mod, args: embeddings.append(args[0]))
model(x_context=x_context, y_context=y_context, x_query=x_query, num_estimators=1)
handle.remove()
note(f"captured {len(embeddings)} tensor(s); shape {tuple(embeddings[0].shape)} "
     "= one learned vector per query row (usable for clustering / similarity)")
stage("END", "done")
