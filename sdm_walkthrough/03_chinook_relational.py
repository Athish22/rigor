"""
Same Track -> Genre task, but WITHOUT flattening: hand SDM the linked tables and
let KumoRelational walk the foreign keys itself (graph neural network over the schema).

  task table : (TrackId, Genre)                 <- what we predict
  tracks     : TrackId, AlbumId, MediaTypeId, Milliseconds, Bytes, UnitPrice
  albums     : AlbumId, ArtistId                <- Track_hasAlbum
  artists    : ArtistId, (row-count features)   <- Album_hasArtist
  relationships = the Chinook foreign keys (same ones RIGOR turns into object properties)

Backends: pyg-lib (CPU) / pylibcugraph (GPU) are only needed by the neighbour SAMPLER
(RelationalData.sampler) used for large databases. Passing explicit RelatedTables, as here,
joins via SDM's own index code and runs on plain CPU torch (verified on Windows 11).

The full tracks/albums/artists tables are given for both context and query
(transductive setting). Labels are NOT in any related table, only in y_context.

Run:  .venv-sdm\\Scripts\\python sdm_walkthrough\\03_chinook_relational.py
"""
import sqlite3
import traceback
from pathlib import Path

import pandas as pd
import torch

import sdm

from sdm_trace import note, pick_device, show_table, stage

HERE = Path(__file__).resolve().parent
DB = HERE / "data" / "Chinook_Sqlite.sqlite"
N_CONTEXT, N_QUERY, SEED, TOP_GENRES = 1500, 600, 0, 9
device = pick_device()

stage(1, "Load the linked tables as-is (no joins)")
con = sqlite3.connect(DB)
tracks = pd.read_sql_query("SELECT TrackId, AlbumId, MediaTypeId, Milliseconds, Bytes, UnitPrice, GenreId FROM Track", con)
albums = pd.read_sql_query("SELECT AlbumId, ArtistId FROM Album", con)
artists = pd.read_sql_query("SELECT ArtistId FROM Artist", con)
genre_names = dict(con.execute("SELECT GenreId, Name FROM Genre").fetchall())
tracks["Genre"] = tracks.pop("GenreId").map(genre_names)
top = tracks["Genre"].value_counts().index[:TOP_GENRES]
tracks["Genre"] = tracks["Genre"].where(tracks["Genre"].isin(top), "Other")
for name, d in [("tracks", tracks), ("albums", albums), ("artists", artists)]:
    note(f"{name:<8} {d.shape}  columns={list(d.columns)}")

stage(2, "Task table + context/query split (labels live ONLY in the task table)")
shuffled = tracks.sample(frac=1.0, random_state=SEED)
ctx_ids = shuffled["TrackId"].iloc[:N_CONTEXT]
qry_ids = shuffled["TrackId"].iloc[N_CONTEXT:N_CONTEXT + N_QUERY]
task = tracks[["TrackId", "Genre"]].set_index("TrackId")
t_ctx = task.loc[ctx_ids].reset_index()
t_qry = task.loc[qry_ids].reset_index()
task_stypes = {"TrackId": "id", "Genre": "categorical"}
T_ctx = sdm.TableTensor.from_pandas(t_ctx, stypes=task_stypes, device=device)
T_qry = sdm.TableTensor.from_pandas(t_qry, stypes=task_stypes, device=device)
x_context, y_context = T_ctx.drop_columns("Genre"), T_ctx[:, "Genre"]
x_query = T_qry.drop_columns("Genre")
show_table(x_context, "x_context (only the key!)", rows=3)
show_table(y_context, "y_context", rows=3)
note("x_* contain just TrackId (stype=id): every feature has to come from the related tables")

stage(3, "RelatedTables: the schema graph SDM will traverse")
feat_tracks = tracks.drop(columns=["Genre"])  # never leak the label into related tables
rel_stypes = {
    "tracks": {"TrackId": "id", "AlbumId": "id", "MediaTypeId": "id",
               "Milliseconds": "numerical", "Bytes": "numerical", "UnitPrice": "numerical"},
    "albums": {"AlbumId": "id", "ArtistId": "id"},
    "artists": {"ArtistId": "id"},
}
frames = {"tracks": feat_tracks, "albums": albums, "artists": artists}
tables = {n: sdm.TableTensor.from_pandas(frames[n], stypes=rel_stypes[n], device=device) for n in frames}
relationships = [
    {"left_table": "tracks", "left_columns": "AlbumId", "right_table": "albums", "right_columns": "AlbumId"},    # Track_hasAlbum
    {"left_table": "albums", "left_columns": "ArtistId", "right_table": "artists", "right_columns": "ArtistId"},  # Album_hasArtist
]
task_links = [{"task_columns": "TrackId", "table": "tracks", "table_columns": "TrackId"}]
related = sdm.RelatedTables(tables=tables, relationships=relationships, task_links=task_links)
for n, t in tables.items():
    show_table(t, f"related['{n}']", rows=2)
for r in relationships:
    note(f"edge  {r['left_table']}.{r['left_columns']}  ->  {r['right_table']}.{r['right_columns']}")
note("task link  task.TrackId -> tracks.TrackId   (where each prediction row enters the graph)")
note("with num_hops=2 a track sees: its own row -> its album -> the album's artist (and siblings via those nodes)")
note("this is the graph equivalent of the SQL JOIN we wrote by hand in script 02")

stage(4, "KumoRelational: per-table row encoders -> GNN over FK edges -> in-context learning")
for mod in ("pyg_lib", "pylibcugraph"):
    try:
        __import__(mod)
        note(f"{mod}: available")
    except ImportError:
        note(f"{mod}: not installed (not needed when RelatedTables are passed explicitly)")
try:
    model = sdm.models.KumoRelational(task="classification", device=device)
    out = model(x_context=x_context, y_context=y_context, x_query=x_query,
                related_context_tables=related, related_query_tables=related, num_hops=2,
                generator=torch.Generator().manual_seed(SEED))
    show_table(out, "out", rows=3)
    classes = list(out.columns[sdm.Stype.numerical])
    pred = [classes[i] for i in out.numerical.argmax(-1).tolist()]
    acc = sum(p == g for p, g in zip(pred, t_qry["Genre"])) / len(pred)
    note(f"relational accuracy {acc:.3f}  (script 02: 0.522 intrinsic-only, 0.950 hand-joined)")
    note("no SQL JOIN was written: the model used the Track -> Album -> Artist links itself")
except Exception as e:  # noqa: BLE001
    print("\n  KumoRelational could not run here:")
    print("  " + "".join(traceback.format_exception_only(type(e), e)).strip().replace("\n", "\n  "))
    note("if the error mentions pyg_lib/pylibcugraph: use Linux/WSL2 + pyg-lib, or an NVIDIA GPU + pylibcugraph")
stage("END", "done")
