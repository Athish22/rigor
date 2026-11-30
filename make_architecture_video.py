"""
Render an animated data-flow video of the structured-schema RIGOR pipeline
(SQL schema -> OWL 2 ontology), following app.py:run_semantic_enrichment and
figures/LLMOntoRAG_2.png (steps a-i).

Real data shown (read from sql_schema/schema_chinook.json at render time):
  - table list, columns and foreign keys
  - FK-dependency processing order (same algorithm as app.traverse_schema_fk_order)
  - retrieval query string (same as app.build_retrieval_query)
  - direct-mapping names (Album_Title, Album_hasArtist, ...) and per-table class/property counts
LLM outputs (Gen-LLM delta, Judge verdicts) and retrieved chunk texts are illustrative
and labelled as such in the video.

Usage:
  python make_architecture_video.py                   # MP4 + GIF into figures/
  python make_architecture_video.py --no-gif
  python make_architecture_video.py --preview 10,30   # write PNG stills at those seconds only
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SCHEMA_PATH = ROOT / "sql_schema" / "schema_chinook.json"
LOGO_PATH = ROOT / "rigor_log_fancyy.png"
OUT_MP4 = ROOT / "figures" / "rigor_architecture_dataflow.mp4"
OUT_GIF = ROOT / "figures" / "rigor_architecture_dataflow.gif"

W, H, FPS = 1920, 1080, 30
TRACE = "Album"  # table traced in detail

# ---------------------------------------------------------------- colours
BG = (12, 16, 27)
BOX = (23, 30, 47)
BOX_DIM = (18, 23, 36)
BORDER = (58, 70, 94)
TEXT = (226, 232, 240)
MUTED = (140, 155, 178)
FAINT = (70, 82, 105)
C = {
    "table": (74, 222, 128),
    "dm": (45, 212, 191),
    "query": (251, 191, 36),
    "ctx": (167, 139, 250),
    "delta": (251, 146, 60),
    "hint": (248, 113, 113),
    "refined": (56, 189, 248),
    "owl": (244, 114, 182),
}
LEGEND = [
    ("table", "SQL table (schema JSON)"),
    ("dm", "Direct-mapping fragment"),
    ("query", "Retrieval query"),
    ("ctx", "Retrieved context (top-k)"),
    ("delta", "Gen-LLM delta-ontology"),
    ("hint", "Judge / validation correction hint"),
    ("refined", "Refined delta merged into core"),
    ("owl", "Final OWL 2 ontology"),
]

# ---------------------------------------------------------------- fonts
FONT_FILES = {
    "regular": "segoeui.ttf", "bold": "segoeuib.ttf", "semi": "seguisb.ttf",
    "light": "segoeuil.ttf", "mono": "consola.ttf", "monob": "consolab.ttf",
    "sym": "seguisym.ttf",
}


@lru_cache(maxsize=None)
def font(size: int, kind: str = "regular"):
    try:
        return ImageFont.truetype(str(Path("C:/Windows/Fonts") / FONT_FILES[kind]), size)
    except OSError:
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default()


# ---------------------------------------------------------------- schema (mirrors app.py)
ETL_PREFIXES = ("s_",)
ETL_EXACT = {"s_ColLineage", "s_Generation", "s_GUID", "s_Lineage"}


def is_etl(col: str) -> bool:
    return col in ETL_EXACT or col.startswith(ETL_PREFIXES)


def load_schema():
    raw = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def fk_order(schema) -> list[str]:
    """Same algorithm as app.traverse_schema_fk_order (Kahn, parents first, sorted)."""
    children = defaultdict(set)
    indeg = {t: 0 for t in schema}
    for child, tbl in schema.items():
        for fk in tbl.get("foreign_keys", []):
            p = fk["references_table"]
            if p in schema and p != child and child not in children[p]:
                children[p].add(child)
                indeg[child] += 1
    roots = sorted(t for t, d in indeg.items() if d == 0)
    q = deque(roots or sorted(schema))
    seen, order = set(), []
    while q:
        t = q.popleft()
        if t in seen:
            continue
        seen.add(t)
        order.append(t)
        for c in sorted(children[t]):
            indeg[c] -= 1
            if indeg[c] <= 0:
                q.append(c)
    order += [t for t in sorted(schema) if t not in seen]
    return order


def xsd(sql_type: str) -> str:
    t = (sql_type or "").upper()
    if "INT" in t:
        return "xsd:integer"
    if any(k in t for k in ("NUMERIC", "DECIMAL", "REAL", "FLOAT", "DOUBLE")):
        return "xsd:decimal"
    if "DATE" in t or "TIME" in t:
        return "xsd:dateTime"
    if "BOOL" in t:
        return "xsd:boolean"
    return "xsd:string"


def op_name(table: str, fk: dict) -> str:
    col = fk["column"]
    if fk["references_table"] == table:
        return f"{table}_{col}"
    if col.lower().endswith("id") and col[:-2]:
        return f"{table}_has{col[:-2]}"
    return f"{table}_has{fk['references_table']}"


SCHEMA = load_schema()
ALPHA_ORDER = list(SCHEMA.keys())
ORDER = fk_order(SCHEMA)
N = len(ORDER)
TRACE_IDX = ORDER.index(TRACE)


def table_counts(t: str):
    tbl = SCHEMA[t]
    fks = {fk["column"] for fk in tbl.get("foreign_keys", [])}
    cols = [c for c in tbl["columns"] if not is_etl(c)]
    return 1, sum(1 for c in cols if c not in fks), sum(1 for c in cols if c in fks)


CUM = [(0, 0, 0)]
for _t in ORDER:
    a, b, c = table_counts(_t)
    p = CUM[-1]
    CUM.append((p[0] + a, p[1] + b, p[2] + c))

TRACE_TBL = SCHEMA[TRACE]
TRACE_FKS = TRACE_TBL.get("foreign_keys", [])
RETRIEVAL_QUERY = (
    f"{TRACE} {TRACE} {' '.join(TRACE_TBL['columns'].keys())} "
    f"{' '.join(fk['references_table'] for fk in TRACE_FKS)}"
).strip()


def dm_snippet() -> list:
    fkcols = {fk["column"]: fk for fk in TRACE_FKS}
    pk = [c for c, v in TRACE_TBL["columns"].items() if v.get("primary_key")]
    lines = [(f"Class: {TRACE}", C["dm"]),
             (f'  Annotations: rdfs:label "{TRACE}"@en,', TEXT),
             (f"    prov:wasDerivedFrom <.../provenance/{TRACE}>", MUTED)]
    for c, v in TRACE_TBL["columns"].items():
        if is_etl(c) or c in fkcols:
            continue
        lines.append((f"DataProperty: {TRACE}_{c}", C["dm"]))
        lines.append((f"  Domain: {TRACE}   Range: {xsd(v.get('type'))}", TEXT))
    for c, fk in fkcols.items():
        lines.append((f"ObjectProperty: {op_name(TRACE, fk)}", C["dm"]))
        lines.append((f"  Domain: {TRACE}   Range: {fk['references_table']}", TEXT))
    lines.append((f"Class: {TRACE}", C["dm"]))
    if pk:
        lines.append((f"  HasKey: {TRACE}_{pk[0]}", TEXT))
    for c, fk in fkcols.items():
        lines.append((f"  SubClassOf: {op_name(TRACE, fk)} some {fk['references_table']}", TEXT))
        lines.append((f"  SubClassOf: {op_name(TRACE, fk)} only {fk['references_table']}", TEXT))
    return lines


TRACE_OP = op_name(TRACE, TRACE_FKS[0]) if TRACE_FKS else f"{TRACE}_rel"
TRACE_PARENT = TRACE_FKS[0]["references_table"] if TRACE_FKS else "Thing"
PARENT_COLS = [c for c in SCHEMA.get(TRACE_PARENT, {}).get("columns", {}) if not c.endswith("Id")] or ["Name"]

# ---------------------------------------------------------------- geometry
SCHEMA_PANEL = (30, 92, 330, 950)
HUB = (390, 560)
DM_BOX = (560, 92, 1040, 212)
RET_BOX = (450, 250, 1092, 950)
EXT_BOX = (480, 300, 1060, 495)
DOC_BOX = (480, 520, 1060, 715)
CORE_BOX = (480, 740, 1060, 935)
GEN_BOX = (1170, 450, 1390, 650)
JUDGE_REGION = (1480, 250, 1890, 640)
JUDGE_BOX = (1500, 292, 1870, 440)
VAL_BOX = (1500, 470, 1870, 625)
REF_CHIP = (1560, 700, 1810, 770)
OUT_BOX = (1440, 680, 1890, 950)
CAPTION_Y = 965


def row_y(i: float) -> float:
    return 168 + i * 70


PATHS = {
    "b": [(390, 543), (390, 152), (560, 152)],
    "c": [(405, 552), (480, 400)],
    "d": [(406, 560), (480, 617)],
    "e": [(405, 568), (480, 835)],
    "dm_gen": [(1040, 152), (1280, 152), (1280, 450)],
    "dm_core": [(1000, 212), (1000, 232), (1076, 232), (1076, 870), (1060, 870)],
    "c_out": [(1060, 420), (1170, 500)],
    "d_out": [(1060, 617), (1170, 552)],
    "e_out": [(1060, 790), (1170, 610)],
    "g": [(1390, 520), (1440, 520), (1440, 366), (1500, 366)],
    "jv": [(1685, 440), (1685, 470)],
    "retry": [(1685, 250), (1685, 232), (1340, 232), (1340, 450)],
    "v_ref": [(1685, 625), (1685, 700)],
    "i": [(1560, 735), (1120, 735), (1120, 905), (1060, 905)],
    "out": [(1060, 920), (1440, 920)],
}
ARROW_LABELS = {
    "b": ("(b)", (402, 300)), "c": ("(c)", (420, 455)), "d": ("(d)", (420, 600)),
    "e": ("(e)", (420, 700)), "dm_gen": ("", (0, 0)), "c_out": ("", (0, 0)),
    "d_out": ("(f)", (1110, 555)), "g": ("(g)", (1395, 470)),
    "retry": ("retry ≤ 2", (1440, 206)), "i": ("(i)", (1300, 708)),
}
ALWAYS_ARROWS = ["b", "c", "d", "e", "dm_gen", "c_out", "d_out", "e_out", "g", "jv", "v_ref", "i"]


# ---------------------------------------------------------------- easing / maths
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(u):
    u = clamp(u)
    return 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2


def prog(t, a, b):
    return ease((t - a) / (b - a)) if b > a else float(t >= a)


def lin(t, a, b):
    return clamp((t - a) / (b - a)) if b > a else float(t >= a)


def lerp(a, b, u):
    return a + (b - a) * u


def mix(c1, c2, u):
    return tuple(int(lerp(x, y, u)) for x, y in zip(c1, c2))


def path_point(pts, u):
    segs = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    lens = [math.dist(a, b) for a, b in segs]
    target = clamp(u) * sum(lens)
    for (a, b), L in zip(segs, lens):
        if target <= L or L == 0:
            k = target / L if L else 0
            return (lerp(a[0], b[0], k), lerp(a[1], b[1], k))
        target -= L
    return pts[-1]


def pulse(t, speed=2.2):
    return 0.5 + 0.5 * math.sin(t * speed * math.pi)


# ---------------------------------------------------------------- drawing primitives
def rgba(c, a=1.0):
    return (c[0], c[1], c[2], int(255 * clamp(a)))


def text(d, xy, s, f, fill, anchor="la", a=1.0):
    d.text(xy, s, font=f, fill=rgba(fill, a), anchor=anchor)


def tw(s, f):
    return f.getlength(s)


def wrap(s, f, width):
    words, lines, cur = s.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if tw(trial, f) <= width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def rbox(d, box, fill, outline=None, width=2, r=14, a=1.0):
    d.rounded_rectangle(box, radius=r, fill=rgba(fill, a) if fill else None,
                        outline=rgba(outline, a) if outline else None, width=width)


def glow(d, box, color, strength, r=14):
    if strength <= 0:
        return
    for i in range(1, 6):
        e = i * 3
        d.rounded_rectangle((box[0] - e, box[1] - e, box[2] + e, box[3] + e), radius=r + e,
                            outline=rgba(color, 0.32 * strength / i), width=3)


def arrow(d, pts, color, width=4, head=15, a=1.0, dash=False, progress=1.0):
    if progress <= 0:
        return
    if progress < 1:
        # truncate path
        segs, total = [], sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
        remaining = total * progress
        cut = [pts[0]]
        for i in range(len(pts) - 1):
            L = math.dist(pts[i], pts[i + 1])
            if remaining >= L:
                cut.append(pts[i + 1])
                remaining -= L
            else:
                k = remaining / L if L else 0
                cut.append((lerp(pts[i][0], pts[i + 1][0], k), lerp(pts[i][1], pts[i + 1][1], k)))
                break
        pts = cut
    col = rgba(color, a)
    if dash:
        for i in range(len(pts) - 1):
            (x1, y1), (x2, y2) = pts[i], pts[i + 1]
            L = math.dist(pts[i], pts[i + 1])
            n = max(1, int(L // 14))
            for k in range(0, n, 2):
                u1, u2 = k / n, min(1, (k + 1) / n)
                d.line([(lerp(x1, x2, u1), lerp(y1, y2, u1)), (lerp(x1, x2, u2), lerp(y1, y2, u2))],
                       fill=col, width=width)
    else:
        d.line(pts, fill=col, width=width, joint="curve")
    if len(pts) >= 2 and math.dist(pts[-2], pts[-1]) > 1:
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        ang = math.atan2(y2 - y1, x2 - x1)
        p1 = (x2 - head * math.cos(ang - 0.45), y2 - head * math.sin(ang - 0.45))
        p2 = (x2 - head * math.cos(ang + 0.45), y2 - head * math.sin(ang + 0.45))
        d.polygon([(x2, y2), p1, p2], fill=col)


def chip(d, center, label, color, a=1.0, size=18, scale=1.0):
    f = font(int(size * scale), "semi")
    w = tw(label, f) + 24 * scale
    h = 34 * scale
    x, y = center
    box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    # soft shadow + glow
    d.rounded_rectangle((box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4), radius=int(h / 2 + 4),
                        fill=rgba(color, 0.22 * a))
    d.rounded_rectangle(box, radius=int(h / 2), fill=rgba(color, a))
    text(d, (x, y + 1), label, f, (12, 16, 27), anchor="mm", a=a)


def packet(d, path, u, label, color, a=1.0, size=18):
    if 0 < u < 1:
        chip(d, path_point(path, u), label, color, a=a, size=size)


def panel(d, box, title, lines, color, a=1.0, note=None, size=18):
    if a <= 0:
        return
    rbox(d, box, (9, 12, 21), outline=color, width=2, r=12, a=a)
    d.rounded_rectangle((box[0], box[1], box[2], box[1] + 40), radius=12, fill=rgba(color, 0.18 * a))
    text(d, (box[0] + 16, box[1] + 20), title, font(19, "semi"), color, anchor="lm", a=a)
    if note:
        text(d, (box[2] - 14, box[1] + 20), note, font(15, "regular"), MUTED, anchor="rm", a=a)
    f = font(size, "mono")
    lh = int(size * 1.36)
    y = box[1] + 54
    maxw = box[2] - box[0] - 32
    for item in lines:
        s, col = (item, TEXT) if isinstance(item, str) else item
        while tw(s, f) > maxw and len(s) > 4:
            s = s[:-2]
        if y + lh > box[3] - 6:
            break
        text(d, (box[0] + 16, y), s, f, col, a=a)
        y += lh


def check_mark(d, xy, ok, a=1.0, size=20):
    text(d, xy, "✓" if ok else "✗", font(size, "sym"), C["table"] if ok else C["hint"], anchor="lm", a=a)


# ---------------------------------------------------------------- the static diagram
def default_state():
    return dict(
        active={},          # component -> colour (glow)
        hot={},             # arrow id -> colour
        row_u=1.0,          # 0 alphabetical order -> 1 FK order
        numbers=1.0,
        rows_in=1.0,
        current=None,
        done=0,             # number of tables (in FK order) completed
        counts=CUM[0],
        merged=0,
        flash=0.0,
        ret_progress={},    # 'c'/'d'/'e' -> 0..1 FAISS search bar
        ret_chips={},       # 'c'/'d'/'e' -> 0..1 chips visible
        gen_status="idle",
        gen_attempt=None,
        verdict=None,       # (text, colour, alpha)
        judge_attempt=None,
        checks=0.0,         # number of validation checks ticked (float for fade)
        refined=0.0,
        out=0.0,
        final_ok=0.0,
        header_right="",
        t=0.0,
    )


def draw_header(d, st):
    d.rectangle((0, 0, W, 72), fill=rgba((9, 12, 21)))
    text(d, (32, 36), "RIGOR", font(32, "bold"), C["refined"], anchor="lm")
    text(d, (152, 38), "structured-schema pipeline  ·  SQL schema → OWL 2 ontology  ·  data flow",
         font(23, "regular"), MUTED, anchor="lm")
    if st["header_right"]:
        text(d, (W - 32, 38), st["header_right"], font(22, "semi"), TEXT, anchor="rm")


def draw_schema_panel(d, st):
    t = st["t"]
    act = st["active"].get("schema")
    rbox(d, SCHEMA_PANEL, BOX, outline=act or BORDER, width=2)
    glow(d, SCHEMA_PANEL, act, 0.5 + 0.5 * pulse(t) if act else 0)
    text(d, (48, 112), "(a) SQL schema", font(24, "semi"), TEXT)
    text(d, (48, 142), f"schema_chinook.json · {N} tables", font(16), MUTED)
    for name in ALPHA_ORDER:
        ia, iff = ALPHA_ORDER.index(name), ORDER.index(name)
        k = ORDER.index(name)
        appear = clamp(st["rows_in"] * (N + 2) - ia)
        if appear <= 0:
            continue
        y = lerp(row_y(ia), row_y(iff), st["row_u"])
        box = (46, y, 314, y + 60)
        is_cur = st["current"] == name
        is_done = k < st["done"]
        fill = mix(BOX, C["table"], 0.18) if is_cur else BOX_DIM
        rbox(d, box, fill, outline=C["table"] if is_cur else (C["table"] if is_done else BORDER),
             width=3 if is_cur else 1, r=10, a=appear)
        if is_cur:
            glow(d, box, C["table"], 0.6 + 0.4 * pulse(t, 3), r=10)
        if st["numbers"] > 0:
            cx, cy = 72, y + 30
            d.ellipse((cx - 15, cy - 15, cx + 15, cy + 15), fill=rgba(C["table"] if (is_cur or is_done) else FAINT, appear * st["numbers"]))
            text(d, (cx, cy), str(k + 1), font(16, "bold"), (12, 16, 27), anchor="mm", a=appear * st["numbers"])
        nx = 98 if st["numbers"] > 0 else 62
        text(d, (nx, y + 6), name, font(21, "semi"), TEXT if not is_done or is_cur else MUTED, a=appear)
        fks = [fk["references_table"] for fk in SCHEMA[name].get("foreign_keys", [])]
        sub = ("FK → " + ", ".join(fks)) if fks else "root (no FK)"
        text(d, (nx, y + 34), sub, font(15), MUTED if fks else FAINT, a=appear)
        if is_done and not is_cur:
            check_mark(d, (288, y + 18), True, a=appear, size=20)


def draw_arrows(d, st):
    for k in ALWAYS_ARROWS:
        col = st["hot"].get(k)
        if col:
            arrow(d, PATHS[k], col, width=5, a=1.0)
        else:
            arrow(d, PATHS[k], FAINT, width=3, a=0.9)
    if "dm_core" in st["hot"]:
        arrow(d, PATHS["dm_core"], st["hot"]["dm_core"], width=3, dash=True)
    if "retry" in st["hot"]:
        arrow(d, PATHS["retry"], st["hot"]["retry"], width=5)
    else:
        arrow(d, PATHS["retry"], FAINT, width=2, dash=True, a=0.8)
    if st["out"] > 0:
        arrow(d, PATHS["out"], st["hot"].get("out", FAINT), width=5, a=st["out"])
    for k, (lab, pos) in ARROW_LABELS.items():
        if lab:
            col = st["hot"].get(k, MUTED)
            text(d, pos, lab, font(19, "semi"), col)
    # hub
    hx, hy = HUB
    hc = st["active"].get("hub", FAINT)
    d.ellipse((hx - 16, hy - 16, hx + 16, hy + 16), fill=rgba(BOX), outline=rgba(hc), width=3)
    text(d, (hx, hy), "↻", font(20, "sym"), hc, anchor="mm")


def comp_box(d, st, key, box, title, sub=None, title_size=24, center=False):
    t = st["t"]
    act = st["active"].get(key)
    rbox(d, box, BOX if act else BOX_DIM, outline=act or BORDER, width=3 if act else 2)
    glow(d, box, act, 0.55 + 0.45 * pulse(t) if act else 0)
    if center:
        cx = (box[0] + box[2]) / 2
        text(d, (cx, box[1] + 22), title, font(title_size, "bold"), TEXT if act else MUTED, anchor="ma")
        if sub:
            text(d, (cx, box[1] + 22 + title_size + 10), sub, font(15, "mono"), MUTED, anchor="ma")
    else:
        text(d, (box[0] + 20, box[1] + 14), title, font(title_size, "semi"), TEXT if act else MUTED)
        if sub:
            text(d, (box[0] + 20, box[1] + 18 + title_size + 6), sub, font(16), MUTED)


def draw_retrieval_box(d, st, key, box, title, sub, src_line):
    comp_box(d, st, key, box, title, sub, title_size=22)
    x0, y0, x1, y1 = box
    text(d, (x0 + 20, y0 + 92), src_line, font(15, "mono"), FAINT if not st["active"].get(key) else MUTED)
    p = st["ret_progress"].get(key, 0)
    if p > 0:
        bx = (x0 + 20, y1 - 46, x0 + 380, y1 - 34)
        rbox(d, bx, (35, 44, 66), r=6)
        rbox(d, (bx[0], bx[1], bx[0] + (bx[2] - bx[0]) * p, bx[3]), C["query"], r=6)
        text(d, (x0 + 20, y1 - 30), "embed query → FAISS search (k = 3)" if p < 1 else "top-3 chunks retrieved",
             font(14), MUTED)
    c = st["ret_chips"].get(key, 0)
    for i in range(3):
        a = clamp(c * 3 - i)
        if a > 0:
            cy = y0 + 70 + i * 40
            chip(d, (x1 - 60, cy), f"top-{i + 1}", C["ctx"], a=a, size=16)


def draw_core_box(d, st):
    t = st["t"]
    act = st["active"].get("core")
    box = CORE_BOX
    rbox(d, box, BOX if act else BOX_DIM, outline=act or BORDER, width=3 if act else 2)
    glow(d, box, act, 0.55 + 0.45 * pulse(t) if act else 0)
    if st["flash"] > 0:
        glow(d, box, C["refined"], st["flash"] * 1.6)
    text(d, (box[0] + 20, box[1] + 14), "(e) Core ontology Oₜ (growing)", font(22, "semi"), TEXT if act else MUTED)
    text(d, (box[0] + 20, box[1] + 46), f"tables merged: {st['merged']}/{N}  ·  re-indexed for every table",
         font(15), MUTED)
    labels = ["classes", "data props", "object props"]
    for i, (lab, v) in enumerate(zip(labels, st["counts"])):
        x = box[0] + 24 + i * 140
        text(d, (x, box[1] + 82), str(v), font(42, "bold"), C["refined"] if st["flash"] > 0.05 else TEXT)
        text(d, (x, box[1] + 136), lab, font(15), MUTED)
    p = st["ret_progress"].get("e", 0)
    if p > 0:
        bx = (box[0] + 20, box[3] - 18, box[0] + 400, box[3] - 10)
        rbox(d, bx, (35, 44, 66), r=4)
        rbox(d, (bx[0], bx[1], bx[0] + (bx[2] - bx[0]) * p, bx[3]), C["query"], r=4)
    c = st["ret_chips"].get("e", 0)
    for i in range(3):
        a = clamp(c * 3 - i)
        if a > 0:
            chip(d, (box[2] - 60, box[1] + 70 + i * 40), f"top-{i + 1}", C["ctx"], a=a, size=16)
    if st["final_ok"] > 0:
        a = st["final_ok"]
        bb = (box[0] + 10, box[1] - 58, box[2] + 10, box[1] - 10)
        rbox(d, bb, (14, 40, 30), outline=C["table"], width=2, r=10, a=a)
        check_mark(d, (bb[0] + 16, (bb[1] + bb[3]) / 2), True, a=a, size=22)
        text(d, (bb[0] + 46, (bb[1] + bb[3]) / 2), "validate_graph_against_rigor(core, schema): 0 errors",
             font(17, "mono"), TEXT, anchor="lm", a=a)


def draw_gen(d, st):
    t = st["t"]
    act = st["active"].get("gen")
    comp_box(d, st, "gen", GEN_BOX, "Gen-LLM", "OntologyLLM", title_size=30, center=True)
    cx = (GEN_BOX[0] + GEN_BOX[2]) / 2
    if st["gen_status"] == "thinking":
        for i in range(3):
            a = 0.3 + 0.7 * pulse(t * 1.5 - i * 0.25, 2)
            d.ellipse((cx - 30 + i * 30 - 7, 575 - 7, cx - 30 + i * 30 + 7, 575 + 7), fill=rgba(C["delta"], a))
    elif st["gen_status"] == "done":
        text(d, (cx, 575), "δ-ontology ready", font(16, "semi"), C["delta"], anchor="mm")
    else:
        text(d, (cx, 575), "Claude · DeepSeek · Mistral", font(14), FAINT, anchor="mm")
    if st["gen_attempt"]:
        text(d, (cx, 620), f"attempt {st['gen_attempt']}", font(15), MUTED, anchor="mm")


def draw_judge(d, st):
    t = st["t"]
    reg_act = st["active"].get("judge") or st["active"].get("val")
    rbox(d, JUDGE_REGION, (16, 21, 34), outline=reg_act or BORDER, width=2, r=18)
    text(d, (JUDGE_REGION[0] + 20, JUDGE_REGION[1] + 8), "(h) Validate & refine δ", font(19, "semi"),
         TEXT if reg_act else MUTED)
    comp_box(d, st, "judge", JUDGE_BOX, "Judge-LLM", "JudgeLLM.judge()", title_size=24)
    if st["judge_attempt"]:
        text(d, (JUDGE_BOX[2] - 18, JUDGE_BOX[1] + 18), f"attempt {st['judge_attempt']}/3", font(15), MUTED, anchor="ra")
    if st["verdict"]:
        label, col, a = st["verdict"]
        if label == "…":
            for i in range(3):
                aa = 0.3 + 0.7 * pulse(t * 1.5 - i * 0.25, 2)
                d.ellipse((1530 + i * 26 - 7, 406 - 7, 1530 + i * 26 + 7, 406 + 7), fill=rgba(C["delta"], aa))
        else:
            f = font(18, "bold")
            bw = tw(label, f) + 28
            rbox(d, (1518, 390, 1518 + bw, 422), col, r=16, a=a)
            text(d, (1518 + bw / 2, 406), label, f, (12, 16, 27), anchor="mm", a=a)
    comp_box(d, st, "val", VAL_BOX, "Deterministic graph validation", None, title_size=19)
    checks = ["Object vs data property types disjoint", "Exactly 1 domain & 1 range per property",
              "XSD ranges on data properties", "Coverage: every table / column / FK"]
    for i, s in enumerate(checks):
        y = VAL_BOX[1] + 52 + i * 25
        a = clamp(st["checks"] - i)
        if a > 0:
            check_mark(d, (VAL_BOX[0] + 18, y), True, a=a, size=17)
        else:
            text(d, (VAL_BOX[0] + 18, y), "○", font(15), FAINT, anchor="lm")
        text(d, (VAL_BOX[0] + 42, y), s, font(15), TEXT if a > 0 else MUTED, anchor="lm")


def draw_refined(d, st):
    if st["refined"] <= 0:
        return
    a = st["refined"]
    rbox(d, REF_CHIP, mix(BOX, C["refined"], 0.25), outline=C["refined"], width=3, r=14, a=a)
    text(d, ((REF_CHIP[0] + REF_CHIP[2]) / 2, REF_CHIP[1] + 22), "refined δ-ontology", font(20, "semi"),
         TEXT, anchor="mm", a=a)
    text(d, ((REF_CHIP[0] + REF_CHIP[2]) / 2, REF_CHIP[1] + 50), f"for table {TRACE}", font(15), MUTED,
         anchor="mm", a=a)


def draw_out(d, st):
    if st["out"] <= 0:
        return
    a = st["out"]
    act = st["active"].get("out")
    rbox(d, OUT_BOX, BOX, outline=act or BORDER, width=3, r=16, a=a)
    if act:
        glow(d, OUT_BOX, act, 0.6 + 0.4 * pulse(st["t"]))
    x, y = OUT_BOX[0] + 24, OUT_BOX[1] + 18
    text(d, (x, y), "enriched_ontology.owl", font(26, "bold"), C["owl"], a=a)
    text(d, (x, y + 38), "OWL/XML · open in Protégé", font(16), MUTED, a=a)
    feats = ["owl:Class / DatatypeProperty / ObjectProperty", "rdfs:label + rdfs:comment", "owl:hasKey for primary keys",
             "some / only restrictions", "PROV-O provenance", "SKOS links to external ontologies"]
    for i, s in enumerate(feats):
        aa = a * clamp(st["out"] * 8 - 1 - i)
        text(d, (x, y + 72 + i * 26), "•  " + s, font(17), TEXT, a=aa)


def draw_caption(d, tag, body, col, a=1.0):
    d.rectangle((0, CAPTION_Y, W, H), fill=rgba((8, 11, 20)))
    d.line((0, CAPTION_Y, W, CAPTION_Y), fill=rgba(col, 0.6), width=2)
    if not tag and not body:
        return
    ft = font(22, "bold")
    tag_w = tw(tag, ft) + 34 if tag else 0
    if tag:
        rbox(d, (32, CAPTION_Y + 26, 32 + tag_w, CAPTION_Y + 66), col, r=20, a=a)
        text(d, (32 + tag_w / 2, CAPTION_Y + 46), tag, ft, (12, 16, 27), anchor="mm", a=a)
    fb = font(25)
    lines = wrap(body, fb, W - 100 - tag_w - 40)
    y0 = CAPTION_Y + 46 - (len(lines[:2]) - 1) * 17
    for i, ln in enumerate(lines[:2]):
        text(d, (32 + tag_w + 24, y0 + i * 34), ln, fb, TEXT, anchor="lm", a=a)


def draw_diagram(img, st):
    d = ImageDraw.Draw(img, "RGBA")
    draw_header(d, st)
    draw_arrows(d, st)
    draw_schema_panel(d, st)
    comp_box(d, st, "dm", DM_BOX, "Direct Mapping", "deterministic · no LLM · Sequeda et al.", title_size=24)
    act_ret = any(st["active"].get(k) for k in ("c", "d", "e"))
    rbox(d, RET_BOX, (17, 26, 44), outline=C["query"] if act_ret else BORDER, width=2, r=20)
    text(d, (RET_BOX[0] + 20, RET_BOX[1] + 10), "Retrieval  ·  RAG over 3 FAISS indexes", font(20, "semi"),
         TEXT if act_ret else MUTED)
    draw_retrieval_box(d, st, "c", EXT_BOX, "(c) External ontology repository",
                       "related concepts in reference ontologies", "music.owl · doremus.ttl · bibo.owl · …")
    draw_retrieval_box(d, st, "d", DOC_BOX, "(d) Domain documents",
                       "textual descriptions of tables / columns", "ChinookDatabaseDocumentation.docx (1200-char chunks)")
    draw_core_box(d, st)
    draw_gen(d, st)
    draw_judge(d, st)
    draw_refined(d, st)
    draw_out(d, st)
    return d


# ---------------------------------------------------------------- scenes
def row_anchor(name):
    i = ORDER.index(name)
    return (314, row_y(i) + 30)


def to_hub(name):
    return [row_anchor(name), HUB]


def caption_at(t, items):
    cur = items[0]
    for it in items:
        if t >= it[0]:
            cur = it
    return cur[1], cur[2], cur[3]


def scene_title(img, t, dur):
    d = ImageDraw.Draw(img, "RGBA")
    a = prog(t, 0.2, 1.4)
    try:
        logo = Image.open(LOGO_PATH).convert("RGBA")
        h = 300
        logo = logo.resize((int(logo.width * h / logo.height), h), Image.LANCZOS)
        if a < 1:
            alpha = logo.getchannel("A").point(lambda v: int(v * a))
            logo.putalpha(alpha)
        img.paste(logo, ((W - logo.width) // 2, 170), logo)
    except Exception:
        text(d, (W / 2, 300), "RIGOR", font(140, "bold"), C["refined"], anchor="mm", a=a)
    a2 = prog(t, 1.0, 2.2)
    text(d, (W / 2, 560), "Retrieval-augmented Iterative Generation of Ontologies with Refinement",
         font(38, "semi"), TEXT, anchor="mm", a=a2)
    text(d, (W / 2, 620), "Architecture & data flow: relational schema  →  OWL 2 ontology",
         font(30), MUTED, anchor="mm", a=a2)
    a3 = prog(t, 2.0, 3.2)
    chips = [("SQL schema", "table"), ("Direct mapping", "dm"), ("RAG context", "ctx"), ("Gen-LLM δ", "delta"),
             ("Judge + validation", "hint"), ("OWL 2", "owl")]
    total = sum(tw(s, font(20, "semi")) + 24 for s, _ in chips) + 60 * (len(chips) - 1)
    x = (W - total) / 2
    for i, (s, k) in enumerate(chips):
        w = tw(s, font(20, "semi")) + 24
        aa = clamp(a3 * len(chips) - i)
        chip(d, (x + w / 2, 740), s, C[k], a=aa, size=20)
        if i < len(chips) - 1:
            arrow(d, [(x + w + 10, 740), (x + w + 50, 740)], MUTED, width=3, head=10, a=aa)
        x += w + 60
    text(d, (W / 2, 850), f"Worked example: the Chinook music database ({N} tables), tracing table “{TRACE}”",
         font(24), MUTED, anchor="mm", a=prog(t, 3.0, 4.0))


def scene_schema(img, t, dur):
    st = default_state()
    st["t"] = t
    st["active"] = {"schema": C["table"]}
    st["rows_in"] = prog(t, 0.6, 2.6)
    st["row_u"] = prog(t, 3.4, 5.6)
    st["numbers"] = prog(t, 5.0, 6.2)
    st["header_right"] = "Step 1 · load schema & order tables"
    d = draw_diagram(img, st)
    # schema json chip flies in
    packet(d, [(30, 30 + 60), (180, 160)], lin(t, 0.0, 0.8), "schema_chinook.json", C["table"])
    if t > 3.2:
        a = prog(t, 3.2, 4.0) * (1 - prog(t, dur - 0.6, dur))
        panel(d, (380, 300, 1180, 610), "traverse_schema_fk_order(schema)",
              ["# Kahn topological sort over FK edges",
               "# parent (referenced) tables come first",
               ("order = " + ", ".join(ORDER[:4]) + ",", C["table"]),
               ("        " + ", ".join(ORDER[4:8]) + ",", C["table"]),
               ("        " + ", ".join(ORDER[8:]), C["table"]),
               "",
               ("# so Artist exists before Album refers to it,", MUTED),
               ("# Album before Track, Track before InvoiceLine …", MUTED)],
              C["table"], a=a)
    tag, body, col = caption_at(t, [
        (0, "(a) Input", "The relational schema (tables, columns, types, primary & foreign keys) is loaded from JSON.", C["table"]),
        (3.2, "(a) FK order", "Tables are traversed in foreign-key dependency order, so parent classes exist before child tables reference them.", C["table"]),
    ])
    draw_caption(d, tag, body, col)


def common_trace_state(t):
    st = default_state()
    st["t"] = t
    st["current"] = TRACE
    st["done"] = TRACE_IDX
    st["counts"] = CUM[TRACE_IDX]
    st["merged"] = TRACE_IDX
    st["header_right"] = f"table {TRACE_IDX + 1}/{N}: {TRACE}"
    return st


def scene_dm(img, t, dur):
    st = common_trace_state(t)
    st["active"] = {"schema": C["table"], "hub": C["table"]}
    if t > 1.8:
        st["hot"]["b"] = C["table"]
    if t > 3.4:
        st["active"]["dm"] = C["dm"]
    if t > 6.4:
        st["hot"]["dm_core"] = C["dm"]
        st["active"]["core"] = C["dm"]
    if t > 8.0:
        st["counts"] = CUM[TRACE_IDX + 1]
        st["merged"] = TRACE_IDX + 1
        st["flash"] = 1 - lin(t, 8.0, 9.5)
    d = draw_diagram(img, st)
    fk_lbl = f"{TRACE}(" + ", ".join(TRACE_TBL["columns"].keys()) + ")"
    packet(d, to_hub(TRACE), lin(t, 0.6, 1.8), fk_lbl, C["table"])
    packet(d, PATHS["b"], prog(t, 1.8, 3.4), fk_lbl, C["table"])
    a = prog(t, 3.6, 4.4)
    panel(d, (1110, 250, 1900, 690), f"render_direct_mapping_manchester('{TRACE}')", dm_snippet(), C["dm"],
          a=a * (1 - prog(t, 9.2, dur)), note="real output, abbreviated")
    packet(d, PATHS["dm_core"], prog(t, 6.4, 8.0), "DM fragment", C["dm"])
    tag, body, col = caption_at(t, [
        (0, f"(a) Table {TRACE_IDX + 1}/{N}", f"Tables 1–{TRACE_IDX} are already done; now the next table, “{TRACE}”, enters the loop.", C["table"]),
        (1.8, "(b) Direct mapping", "A deterministic direct mapping turns the table into an OWL fragment: one class, a data property per column, an object property per FK.", C["dm"]),
        (6.4, "(b) Merge first", "The direct-mapping fragment is merged into the core ontology before any LLM runs, which guarantees full schema coverage.", C["dm"]),
    ])
    draw_caption(d, tag, body, col)


def scene_retrieval(img, t, dur):
    st = common_trace_state(t)
    st["counts"] = CUM[TRACE_IDX + 1]
    st["merged"] = TRACE_IDX + 1
    st["active"] = {"schema": C["table"], "hub": C["query"]}
    st["hot"]["b"] = None
    if t > 2.2:
        for k in ("c", "d", "e"):
            st["hot"][k] = C["query"]
    if t > 3.8:
        for k in ("c", "d", "e"):
            st["active"][k] = C["query"]
        st["active"]["core"] = C["query"]
    for k in ("c", "d", "e"):
        st["ret_progress"][k] = lin(t, 4.4, 7.2)
        st["ret_chips"][k] = lin(t, 7.2, 8.6)
    if t > 7.2:
        for k in ("c", "d", "e"):
            st["active"][k] = C["ctx"]
        st["active"]["core"] = C["ctx"]
    st["hot"] = {k: v for k, v in st["hot"].items() if v}
    d = draw_diagram(img, st)
    packet(d, to_hub(TRACE), lin(t, 0.4, 1.6), "query", C["query"])
    if 1.0 < t < 15:
        a = prog(t, 1.0, 1.6) * (1 - prog(t, 2.6, 3.2))
        panel(d, (560, 300, 1340, 420), "build_retrieval_query('Album')", [(f'"{RETRIEVAL_QUERY}"', C["query"])],
              C["query"], a=a, note="real")
    for k in ("c", "d", "e"):
        packet(d, PATHS[k], prog(t, 2.2, 3.8), "query", C["query"], size=16)
    a = prog(t, 8.6, 9.4) * (1 - prog(t, dur - 0.5, dur))
    cols = ", ".join(PARENT_COLS)
    panel(d, (1110, 250, 1900, 700), "retrieved context for Album (top-3 each)", [
        ("(c) external ontologies", C["ctx"]),
        '  [music.owl] Class "live album"',
        '     skos:altLabel "concert album" …',
        "",
        ("(d) domain documents", C["ctx"]),
        "  [ChinookDatabaseDocumentation.docx]",
        "  Album: title of an album, linked to the",
        "  artist who recorded it …",
        "",
        ("(e) core ontology O_t (built so far)", C["ctx"]),
        f"  Class: {TRACE_PARENT}   DataProperty: {TRACE_PARENT}_{PARENT_COLS[0]}",
        f"  ObjectProperty: {TRACE}_has{TRACE_PARENT} → {TRACE_PARENT}",
    ], C["ctx"], a=a, note="excerpts · illustrative")
    tag, body, col = caption_at(t, [
        (0, "(c–e) Query", "A retrieval query is built from the table name, its columns and its FK targets.", C["query"]),
        (2.2, "(c–e) Retrieve", "The query is embedded (all-MiniLM-L6-v2) and searched in three FAISS indexes: external ontologies, domain documents, and the current core ontology.", C["query"]),
        (7.2, "(c–e) Context", "Each source returns its top-3 chunks. The core index is rebuilt every iteration, so later tables see concepts created for earlier ones.", C["ctx"]),
    ])
    draw_caption(d, tag, body, col)


DELTA_V1 = [
    (f"Class: {TRACE}", C["delta"]),
    '  Annotations: rdfs:comment "A music release by',
    '    one artist, containing one or more tracks."@en,',
    "    skos:closeMatch <music.owl#…album>",
    f"  SubClassOf: {TRACE_OP} some {TRACE_PARENT}",
    (f"ObjectProperty: {TRACE_OP}", C["delta"]),
    '  Annotations: rdfs:label "recorded by"@en',
    (f"DataProperty: {TRACE}_ReleaseYear", C["hint"]),
    ("  Domain: Album   Range: xsd:gYear", C["hint"]),
]


def scene_gen(img, t, dur):
    st = common_trace_state(t)
    st["counts"] = CUM[TRACE_IDX + 1]
    st["merged"] = TRACE_IDX + 1
    st["active"] = {"schema": C["table"]}
    for k in ("c", "d", "e"):
        st["ret_chips"][k] = 1 - lin(t, 0.3, 1.2)
    if t < 3.4:
        for k in ("c_out", "d_out", "e_out"):
            st["hot"][k] = C["ctx"]
        st["hot"]["dm_gen"] = C["dm"]
        st["active"]["dm"] = C["dm"]
    if t > 2.6:
        st["active"]["gen"] = C["delta"]
        st["gen_status"] = "thinking"
        st["gen_attempt"] = 1
    if t > 7.0:
        st["gen_status"] = "done"
    d = draw_diagram(img, st)
    u = prog(t, 0.3, 3.0)
    packet(d, PATHS["c_out"], u, "ext ctx", C["ctx"], size=15)
    packet(d, PATHS["d_out"], u, "doc ctx", C["ctx"], size=15)
    packet(d, PATHS["e_out"], u, "core ctx", C["ctx"], size=15)
    packet(d, PATHS["dm_gen"], prog(t, 0.0, 2.8), "DM fragment", C["dm"], size=16)
    packet(d, PATHS["dm_gen"], prog(t, 0.5, 3.2), "schema + FK JSON", C["table"], size=16)
    a = prog(t, 3.0, 3.6) * (1 - prog(t, 6.6, 7.1))
    panel(d, (1430, 250, 1900, 640), "OntologyLLM.generate(…)", [
        ("table_name", C["table"]), ("schema_str, foreign_keys_str", C["table"]),
        ("direct_mapping", C["dm"]), ("documents", C["ctx"]), ("core_context", C["ctx"]),
        ("external_context", C["ctx"]), ("correction_hint  (empty)", C["hint"]),
        "", ("→ Manchester-syntax δ-ontology", C["delta"]),
    ], C["delta"], a=a, note="prompt inputs")
    a2 = prog(t, 7.0, 7.6)
    panel(d, (1430, 250, 1900, 640), "δ-ontology, attempt 1", DELTA_V1, C["delta"], a=a2,
          note="illustrative", size=16)
    tag, body, col = caption_at(t, [
        (0, "(f) Assemble", "The direct mapping, schema/FK JSON and all retrieved context are packed into one prompt for the generator LLM.", C["ctx"]),
        (3.0, "(f) Gen-LLM", "The Gen-LLM proposes a delta-ontology: labels, comments, restrictions and alignments that go beyond the bare schema.", C["delta"]),
        (7.0, "(f) δ-ontology", "Output is a Manchester-syntax delta for this table only. It is not trusted yet; next comes validation.", C["delta"]),
    ])
    draw_caption(d, tag, body, col)


def scene_judge(img, t, dur):
    st = common_trace_state(t)
    st["counts"] = CUM[TRACE_IDX + 1]
    st["merged"] = TRACE_IDX + 1
    st["active"] = {"schema": C["table"]}
    st["gen_status"] = "done"
    st["gen_attempt"] = 1
    st["judge_attempt"] = None
    # attempt 1
    if t < 2.0:
        st["hot"]["g"] = C["delta"]
        st["active"]["gen"] = C["delta"]
    if t > 1.6:
        st["active"]["judge"] = C["delta"]
        st["judge_attempt"] = 1
        st["verdict"] = ("…", None, 1)
    if t > 2.8:
        st["verdict"] = ("REJECTED", C["hint"], prog(t, 2.8, 3.2))
        st["active"]["judge"] = C["hint"]
    if 3.5 < t < 6.6:
        st["hot"]["retry"] = C["hint"]
    if t > 5.6:
        st["active"]["gen"] = C["delta"]
        st["gen_status"] = "thinking"
        st["gen_attempt"] = 2
    if t > 7.0:
        st["gen_status"] = "done"
    if 7.0 < t < 8.8:
        st["hot"]["g"] = C["delta"]
    if t > 8.6:
        st["active"].pop("gen", None)
        st["judge_attempt"] = 2
        st["active"]["judge"] = C["delta"]
        st["verdict"] = ("…", None, 1)
    if t > 9.4:
        st["verdict"] = ("APPROVED_WITH_CORRECTIONS", C["table"], prog(t, 9.4, 9.8))
        st["active"]["judge"] = C["table"]
    if t > 10.4:
        st["hot"]["jv"] = C["refined"]
        st["active"]["val"] = C["refined"]
        st["checks"] = lin(t, 11.0, 12.6) * 4
    if t > 12.8:
        st["hot"]["v_ref"] = C["refined"]
        st["refined"] = prog(t, 13.3, 13.9)
    d = draw_diagram(img, st)
    packet(d, PATHS["g"], prog(t, 0.0, 1.6), "δ v1", C["delta"])
    packet(d, PATHS["retry"], prog(t, 3.6, 5.8), "correction_hint", C["hint"])
    packet(d, PATHS["g"], prog(t, 7.0, 8.6), "δ v2", C["delta"])
    packet(d, [(1685, 430), (1685, 480)], prog(t, 10.4, 11.0), "parsed graph", C["refined"], size=15)
    packet(d, PATHS["v_ref"], prog(t, 12.8, 13.4), "refined δ", C["refined"])
    pa = prog(t, 3.0, 3.5) * (1 - prog(t, 8.4, 8.9))
    panel(d, (1110, 680, 1900, 952), "Judge verdict · attempt 1 → REJECTED", [
        ("critical:", C["hint"]),
        (f"  {TRACE}_ReleaseYear is not a column of {TRACE};", TEXT),
        ("  hallucinated property, not grounded in schema", TEXT),
        "",
        ("→ fed back to Gen-LLM as correction_hint", C["hint"]),
    ], C["hint"], a=pa, note="illustrative", size=17)
    pb = prog(t, 9.6, 10.1) * (1 - prog(t, 12.6, 13.1))
    panel(d, (1110, 680, 1900, 952), "Judge verdict · attempt 2 → APPROVED_WITH_CORRECTIONS", [
        ("δ v2 drops ReleaseYear; Judge adds a missing", TEXT),
        (f"rdfs:comment on {TRACE_OP} and returns the", TEXT),
        ("corrected fragment, which is then parsed into RDF", TEXT),
        "",
        ("next: deterministic validation of core + δ", C["refined"]),
    ], C["table"], a=pb, note="illustrative", size=17)
    tag, body, col = caption_at(t, [
        (0, "(g) Judge", "The delta goes to the Judge-LLM, which checks it against the schema, the direct mapping and the core ontology.", C["delta"]),
        (2.8, "(h) Rejected", "Rejection: the Judge's critical issues return to the Gen-LLM as a correction hint (at most 2 retries).", C["hint"]),
        (7.0, "(h) Retry", "The Gen-LLM regenerates with the hint; the Judge approves, optionally returning a corrected fragment.", C["delta"]),
        (10.4, "(h) Deterministic", "The parsed fragment is merged into a copy of the core and checked by code. Any error is also sent back as a correction hint.", C["refined"]),
    ])
    draw_caption(d, tag, body, col)


def scene_merge(img, t, dur):
    st = common_trace_state(t)
    st["counts"] = CUM[TRACE_IDX + 1]
    st["merged"] = TRACE_IDX + 1
    st["active"] = {"schema": C["table"]}
    st["checks"] = 4 * (1 - lin(t, 0.0, 0.6))
    st["refined"] = 1 - prog(t, 0.2, 0.6)
    if t < 2.6:
        st["hot"]["i"] = C["refined"]
        st["active"]["core"] = C["refined"]
    if 1.8 < t < 3.0:
        st["flash"] = 1 - lin(t, 1.8, 3.0)
    ff0, step = 3.0, 1.35
    rest = ORDER[TRACE_IDX + 1:]
    k = None
    if t >= ff0:
        k = min(len(rest) - 1, int((t - ff0) / step))
        local = (t - ff0) - k * step
        st["current"] = rest[k]
        st["done"] = TRACE_IDX + 1 + k
        st["counts"] = CUM[TRACE_IDX + 1 + k + (1 if local > step * 0.75 else 0)]
        st["merged"] = TRACE_IDX + 1 + k + (1 if local > step * 0.75 else 0)
        st["header_right"] = f"table {TRACE_IDX + 2 + k}/{N}: {rest[k]}  (fast-forward)"
        ph = local / step
        st["hot"] = {"b": C["table"], "c": C["query"], "d": C["query"], "e": C["query"],
                     "c_out": C["ctx"], "d_out": C["ctx"], "e_out": C["ctx"], "dm_gen": C["dm"],
                     "g": C["delta"], "jv": C["refined"], "v_ref": C["refined"], "i": C["refined"]}
        if ph < 0.25:
            st["active"].update({"dm": C["dm"]})
        elif ph < 0.45:
            st["active"].update({"c": C["ctx"], "d": C["ctx"], "e": C["ctx"]})
        elif ph < 0.6:
            st["active"].update({"gen": C["delta"]})
        elif ph < 0.75:
            st["active"].update({"judge": C["table"], "val": C["refined"]})
        else:
            st["active"].update({"core": C["refined"]})
            st["flash"] = 1 - (ph - 0.75) / 0.25
        if t > ff0 + len(rest) * step - 0.3:
            st["done"] = N
            st["current"] = None
    d = draw_diagram(img, st)
    packet(d, PATHS["i"], prog(t, 0.2, 2.0), "refined δ", C["refined"])
    if k is not None and st["current"]:
        local = (t - ff0) - k * step
        packet(d, [row_anchor(st["current"]), HUB, (390, 152), (560, 152)], lin(local, 0, step * 0.3),
               st["current"], C["table"], size=16)
    if t < 3.0:
        a = prog(t, 1.8, 2.2) * (1 - prog(t, 2.6, 3.0))
        text(d, (770, 718), "Oₜ  →  Oₜ₊₁", font(28, "bold"), C["refined"], anchor="mm", a=a)
    tag, body, col = caption_at(t, [
        (0, "(i) Integrate", f"The validated, refined delta is merged into the core ontology: Oₜ grows into Oₜ₊₁ and becomes retrieval context for later tables.", C["refined"]),
        (3.0, "Iterate", f"The same loop runs for every remaining table in FK order ({', '.join(rest)}).", C["table"]),
    ])
    draw_caption(d, tag, body, col)


def scene_output(img, t, dur):
    st = default_state()
    st["t"] = t
    st["done"] = N
    st["counts"] = CUM[N]
    st["merged"] = N
    st["header_right"] = f"all {N} tables processed"
    st["active"] = {"core": C["table"]}
    st["final_ok"] = prog(t, 0.6, 1.4)
    st["out"] = prog(t, 2.6, 3.4)
    if t > 3.2:
        st["hot"]["out"] = C["owl"]
    if t > 5.0:
        st["active"]["out"] = C["owl"]
        st["active"].pop("core", None)
        st["out"] = 0.999 + 0.001 * prog(t, 5.0, 7.0)  # keep box drawn; features fade via draw_out
    d = draw_diagram(img, st)
    packet(d, PATHS["out"], prog(t, 3.4, 5.0), "serialize OWL/XML", C["owl"])
    tag, body, col = caption_at(t, [
        (0, "Final check", "After the last table, the whole ontology is validated once more against the full schema.", C["table"]),
        (3.4, "Output", f"The result is serialized as OWL/XML: {CUM[N][0]} classes, {CUM[N][1]} data and {CUM[N][2]} object properties from the backbone, plus LLM enrichments.", C["owl"]),
    ])
    draw_caption(d, tag, body, col)


def scene_end(img, t, dur):
    d = ImageDraw.Draw(img, "RGBA")
    a = prog(t, 0.0, 0.8)
    text(d, (W / 2, 150), "RIGOR · data-flow legend", font(46, "bold"), TEXT, anchor="mm", a=a)
    x0, y0 = 560, 250
    for i, (k, lab) in enumerate(LEGEND):
        aa = clamp(a * 10 - i * 0.6)
        y = y0 + i * 70
        d.rounded_rectangle((x0, y, x0 + 70, y + 36), radius=18, fill=rgba(C[k], aa))
        text(d, (x0 + 100, y + 18), lab, font(28), TEXT, anchor="lm", a=aa)
    text(d, (W / 2, 880), "Direct mapping → FK-ordered RAG enrichment → Judge + deterministic validation → OWL 2",
         font(26), MUTED, anchor="mm", a=prog(t, 0.8, 1.6))
    text(d, (W / 2, 930), "Fathallah et al., ISWC 2026  ·  arXiv:2506.01232", font(22), FAINT, anchor="mm",
         a=prog(t, 1.0, 1.8))


SCENES = [
    (6.0, scene_title),
    (8.0, scene_schema),
    (10.0, scene_dm),
    (16.0, scene_retrieval),
    (12.0, scene_gen),
    (14.0, scene_judge),
    (10.0, scene_merge),
    (10.0, scene_output),
    (4.0, scene_end),
]
TOTAL = sum(s[0] for s in SCENES)


def render_frame(tg: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    acc = 0.0
    for dur, fn in SCENES:
        if tg < acc + dur or fn is SCENES[-1][1]:
            fn(img, tg - acc, dur)
            break
        acc += dur
    # global fade in/out
    fade = min(prog(tg, 0, 0.6), 1 - prog(tg, TOTAL - 0.8, TOTAL))
    if fade < 1:
        img = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), img, fade)
    return img


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    sys.exit("ffmpeg not found on PATH")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", help="comma-separated seconds; write PNG stills only")
    ap.add_argument("--preview-dir", default=str(ROOT / "figures" / "video_preview"))
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--out", default=str(OUT_MP4))
    args = ap.parse_args()

    if args.preview:
        out = Path(args.preview_dir)
        out.mkdir(parents=True, exist_ok=True)
        for s in args.preview.split(","):
            p = out / f"frame_{float(s):06.2f}.png"
            render_frame(float(s)).save(p)
            print(p)
        return

    ffmpeg = find_ffmpeg()
    out_mp4 = Path(args.out)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(round(TOTAL * FPS))
    print(f"FK order: {ORDER}")
    print(f"Rendering {nframes} frames ({TOTAL:.0f}s @ {FPS}fps) -> {out_mp4}")
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE)
    for i in range(nframes):
        proc.stdin.write(render_frame(i / FPS).tobytes())
        if i % (FPS * 10) == 0:
            print(f"  {i / FPS:5.1f}s / {TOTAL:.0f}s", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit("ffmpeg failed while encoding MP4")
    print(f"MP4 written: {out_mp4}")

    if not args.no_gif:
        out_gif = out_mp4.with_suffix(".gif")
        vf = ("fps=10,scale=960:-1:flags=lanczos,split[s0][s1];"
              "[s0]palettegen=max_colors=128:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(out_mp4), "-vf", vf, str(out_gif)], check=True)
        print(f"GIF written: {out_gif} ({out_gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
