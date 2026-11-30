"""
Write example datasets into sdm_walkthrough/datasets/ as <name>.csv + <name>.json.

The .json sidecar tells build_web_results.py what to predict:
  {
    "title": "...", "description": "...", "source": "...",
    "task": "classification" | "regression",
    "target": "<column to predict>",
    "display_only": ["<columns shown on the page but NOT given to the model>"],
    "n_context": 1500, "n_query": 400
  }
Add your own dataset the same way: drop a CSV + JSON in the folder and rerun build_web_results.py.
"""
import json
import sqlite3
from pathlib import Path

from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

HERE = Path(__file__).resolve().parent
OUT = HERE / "datasets"
DB = HERE / "data" / "Chinook_Sqlite.sqlite"
OUT.mkdir(exist_ok=True)


def save(name, df, meta):
    df.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{name:<24} {df.shape}  target={meta['target']} ({meta['task']})")


# 1. Breast cancer (binary classification) -- NVIDIA's quickstart dataset
bc = load_breast_cancer(as_frame=True)
df = bc.frame.copy()
df["diagnosis"] = df.pop("target").map(dict(enumerate(bc.target_names)))
save("breast_cancer", df, {
    "title": "Breast cancer diagnosis",
    "description": "Cell-nucleus measurements from breast-mass biopsies. Predict malignant vs benign.",
    "source": "scikit-learn (Wisconsin Diagnostic Breast Cancer); NVIDIA SDM quickstart",
    "task": "classification", "target": "diagnosis", "display_only": [],
    "n_context": 300, "n_query": 269,
})

# 2. Wine (3-class classification)
wn = load_wine(as_frame=True)
df = wn.frame.copy()
df["cultivar"] = df.pop("target").map({0: "cultivar A", 1: "cultivar B", 2: "cultivar C"})
save("wine", df, {
    "title": "Wine cultivar",
    "description": "Chemical analysis of Italian wines. Predict which of three grape cultivars it came from.",
    "source": "scikit-learn (UCI Wine)",
    "task": "classification", "target": "cultivar", "display_only": [],
    "n_context": 100, "n_query": 78,
})

# 3. Diabetes (regression)
db = load_diabetes(as_frame=True, scaled=False)
df = db.frame.rename(columns={"target": "progression", "s1": "tc", "s2": "ldl", "s3": "hdl",
                              "s4": "tch", "s5": "ltg", "s6": "glucose"})
df["sex"] = df["sex"].map({1.0: "F", 2.0: "M"})
save("diabetes", df, {
    "title": "Diabetes progression",
    "description": "Baseline patient measurements. Predict a disease-progression score one year later (25 to 346).",
    "source": "scikit-learn (Efron et al., 2004)",
    "task": "regression", "target": "progression", "display_only": [],
    "n_context": 300, "n_query": 142,
})

# 4 + 5. Chinook (the schema RIGOR maps to OWL)
if DB.exists():
    con = sqlite3.connect(DB)
    import pandas as pd
    base = pd.read_sql_query(
        """
        SELECT t.TrackId, t.Name AS Track, t.Milliseconds, t.Bytes, t.UnitPrice,
               m.Name AS MediaType, ar.Name AS Artist, COALESCE(t.Composer, '?') AS Composer,
               g.Name AS Genre
        FROM Track t
        JOIN MediaType m ON m.MediaTypeId = t.MediaTypeId
        JOIN Album  al   ON al.AlbumId    = t.AlbumId
        JOIN Artist ar   ON ar.ArtistId   = al.ArtistId
        JOIN Genre  g    ON g.GenreId     = t.GenreId
        """, con)
    top = base["Genre"].value_counts().index[:9]
    g = base.copy()
    g["Genre"] = g["Genre"].where(g["Genre"].isin(top), "Other")
    save("chinook_track_genre", g, {
        "title": "Chinook: track genre",
        "description": "Predict each track's genre (RIGOR's Track_hasGenre link) from its length, size, price, "
                       "media type, artist and composer. Top 9 genres plus Other.",
        "source": "Chinook sample database (lerocha/chinook-database), joined Track, Album, Artist, MediaType, Genre",
        "task": "classification", "target": "Genre", "display_only": ["TrackId", "Track"],
        "n_context": 1500, "n_query": 400,
    })
    d = base.drop(columns=["Bytes", "Milliseconds"]).assign(Seconds=(base["Milliseconds"] / 1000).round(1))
    d = d[d["Seconds"] < 1200]  # drop multi-hour TV episodes so the scale stays readable
    save("chinook_track_length", d, {
        "title": "Chinook: track length",
        "description": "Predict a track's length in seconds from its genre, media type, artist, composer and price. "
                       "File size is withheld because it gives the answer away.",
        "source": "Chinook sample database (lerocha/chinook-database)",
        "task": "regression", "target": "Seconds", "display_only": ["TrackId", "Track"],
        "n_context": 1500, "n_query": 400,
    })
else:
    print(f"skipped Chinook datasets: {DB} not found")
