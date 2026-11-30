"""
SDM on the Chinook database (the same schema RIGOR maps to OWL).

Task: predict each Track's Genre, i.e. the value of RIGOR's object property
`Track_hasGenre` (FK Track.GenreId -> Genre). Framed as 10-class classification
(top-9 genres + "Other").

Two feature sets, to show why relational context matters:
  A) intrinsic Track columns only      : Milliseconds, Bytes, UnitPrice, MediaType
  B) A + columns reached by FK joins   : Track->Album->Artist (Album_hasArtist), Composer
     (KumoTabular only accepts ONE flat table, so the FK walk is done by us in SQL;
      KumoRelational would do it itself -> see 03_chinook_relational_attempt.py)

Run:  .venv-sdm\\Scripts\\python sdm_walkthrough\\02_chinook_track_genre.py
Env:  SDM_SIZE=small|medium|large (default small), N_CONTEXT (default 1500), N_QUERY (default 600)
"""
import os
import sqlite3
import time
from pathlib import Path

import pandas as pd
import torch

import sdm

from sdm_trace import note, pick_device, show_table, stage

HERE = Path(__file__).resolve().parent
DB = HERE / "data" / "Chinook_Sqlite.sqlite"
OUT = HERE / "output"
SIZE = os.environ.get("SDM_SIZE", "small")
N_CONTEXT = int(os.environ.get("N_CONTEXT", 1500))
N_QUERY = int(os.environ.get("N_QUERY", 600))
TOP_GENRES = 9
E = 2
SEED = 0

device = pick_device()
if not DB.exists():
    raise SystemExit(f"Missing {DB}. Download it with:\n  curl -L -o {DB} "
                     "https://github.com/lerocha/chinook-database/releases/download/v1.4.5/Chinook_Sqlite.sqlite")

# ---------------------------------------------------------------------------
stage(1, "Relational source: Chinook SQLite (Track -> Album -> Artist, Track -> Genre, Track -> MediaType)")
con = sqlite3.connect(DB)
for t in ["Track", "Album", "Artist", "Genre", "MediaType"]:
    note(f"{t:<10} {con.execute(f'select count(*) from {t}').fetchone()[0]:>5} rows")

# ---------------------------------------------------------------------------
stage(2, "Flatten with SQL joins (the FK walk RIGOR models as object properties)")
df = pd.read_sql_query(
    """
    SELECT t.TrackId,
           t.Milliseconds, t.Bytes, t.UnitPrice,
           m.Name                     AS MediaType,     -- Track_hasMediaType
           ar.Name                    AS Artist,        -- Track_hasAlbum -> Album_hasArtist
           COALESCE(t.Composer, '?')  AS Composer,
           g.Name                     AS Genre          -- TARGET: Track_hasGenre
    FROM Track t
    JOIN MediaType m ON m.MediaTypeId = t.MediaTypeId
    JOIN Album  al   ON al.AlbumId    = t.AlbumId
    JOIN Artist ar   ON ar.ArtistId   = al.ArtistId
    JOIN Genre  g    ON g.GenreId     = t.GenreId
    """, con)
top = df["Genre"].value_counts().index[:TOP_GENRES]
df["Genre"] = df["Genre"].where(df["Genre"].isin(top), "Other")
print(df.head(5).to_string(index=False))
note(f"flat table {df.shape}; target distribution: {df['Genre'].value_counts().to_dict()}")

# stratified context/query split
rng = df.sample(frac=1.0, random_state=SEED)
frac_c = N_CONTEXT / len(df)
ctx = rng.groupby("Genre", group_keys=False).apply(lambda g: g.sample(frac=frac_c, random_state=SEED))
rest = rng.drop(ctx.index)
qry = rest.sample(n=min(N_QUERY, len(rest)), random_state=SEED)
note(f"context rows {len(ctx)}, query rows {len(qry)} (stratified by genre, seed {SEED})")
unseen = (~qry["Artist"].isin(ctx["Artist"])).mean()
note(f"{unseen:.0%} of query tracks are by artists that never appear in the context")

FEATURES = {
    "A_intrinsic_only": ["Milliseconds", "Bytes", "UnitPrice", "MediaType"],
    "B_with_FK_joins": ["Milliseconds", "Bytes", "UnitPrice", "MediaType", "Artist", "Composer"],
}

model = None
results = {}
for set_name, cols in FEATURES.items():
    # -----------------------------------------------------------------------
    stage(f"3.{set_name}", f"TableTensors for feature set {set_name}: {cols}")
    stypes = sdm.infer_stypes(df[cols + ["Genre"]], overrides={"Genre": "categorical"})
    note("inferred stypes: " + ", ".join(f"{c}={s}" for c, s in stypes.items()))
    t_ctx = sdm.TableTensor.from_pandas(df=ctx[cols + ["Genre"]].reset_index(drop=True), stypes=stypes, device=device)
    t_qry = sdm.TableTensor.from_pandas(df=qry[cols + ["Genre"]].reset_index(drop=True), stypes=stypes, device=device)
    x_context, y_context = t_ctx.drop_columns("Genre"), t_ctx[:, "Genre"]
    x_query, y_query = t_qry.drop_columns("Genre"), t_qry[:, "Genre"]
    show_table(x_context, "x_context", rows=3)
    show_table(y_context, "y_context", rows=3)
    note("categorical features (MediaType, Artist, Composer) get turned into numbers INSIDE the recipe:")
    note("AlignCategories -> AddCategoryCounts (frequency feature) -> ToNumerical -> standardize")

    if model is None:
        stage(4, f"Load KumoTabular ({SIZE}) classifier")
        model = sdm.models.KumoTabular(task="classification", size=SIZE, device=device)
        n_cls = len(top) + 1
        note(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters; {n_cls} classes "
             + ("fit the native 10-way head" if n_cls <= 10
                else "> 10 native outputs -> SDM uses ECOC (error-correcting output codes)"))

    # -----------------------------------------------------------------------
    stage(f"5.{set_name}", "fit (in-context, no gradients) -> predict")
    t0 = time.perf_counter()
    model.fit(x=x_context, y=y_context, num_estimators=E, generator=torch.Generator().manual_seed(SEED))
    out = model.predict(x_query)
    model.clear()
    note(f"fit+predict took {time.perf_counter() - t0:.1f}s on {device}")
    show_table(out, "out (class probabilities)", rows=3)

    classes = list(out.columns[sdm.Stype.numerical])
    probs = out.to_pandas()
    pred = [classes[i] for i in out.numerical.argmax(-1).tolist()]
    truth = qry["Genre"].tolist()
    acc = sum(p == t for p, t in zip(pred, truth)) / len(truth)
    results[set_name] = (acc, pred, probs)
    note(f"accuracy {acc:.3f}")

# ---------------------------------------------------------------------------
stage(6, "Compare and save")
truth = qry["Genre"].tolist()
majority = ctx["Genre"].value_counts().index[0]
base = sum(t == majority for t in truth) / len(truth)
note(f"majority-class baseline (always '{majority}'): {base:.3f}")
for name, (acc, _, _) in results.items():
    note(f"{name:<18} accuracy {acc:.3f}")

acc_b, pred_b, probs_b = results["B_with_FK_joins"]
report = qry[["TrackId", "Artist", "MediaType", "Genre"]].reset_index(drop=True).copy()
report["pred_A_intrinsic"] = results["A_intrinsic_only"][1]
report["pred_B_fk_joins"] = pred_b
report["confidence_B"] = probs_b.max(axis=1).round(3)
per_genre = report.assign(ok=report["Genre"] == report["pred_B_fk_joins"]).groupby("Genre")["ok"].agg(["mean", "size"])
print("\n  per-genre accuracy (feature set B):")
print("  " + per_genre.sort_values("size", ascending=False).round(3).to_string().replace("\n", "\n  "))
print("\n  sample predictions:")
print("  " + report.head(10).to_string(index=False).replace("\n", "\n  "))
OUT.mkdir(exist_ok=True)
path = OUT / "track_genre_predictions.csv"
report.to_csv(path, index=False)
note(f"saved {path}")
note("in RIGOR terms each row is a candidate triple  <track_i> :Track_hasGenre <genre_j>  with a confidence")
stage("END", "done")
