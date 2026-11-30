#!/usr/bin/env python3
"""Draw where groups 077/634 stand in the CASP17 assessment, as SVG (stdlib only), rasterised with rsvg-convert.

    python3 docs/figures/casp17_ranking.py            # draw from casp17_ranking.csv
    python3 docs/figures/casp17_ranking.py --fetch    # re-read the leaderboards first, then draw

The numbers are the Prediction Center's own: every group's score in the leaderboard of its section under the
**assessors' formula** (the tab beside the single-measure one), which is printed in each panel. Nothing here is
recomputed from the per-model scores - the formula's Z-scores depend on the field a target was scored against, so
the published leaderboard is the only faithful source. `--fetch` asks each leaderboard CGI for one view and writes
`casp17_ranking.csv`: one row per group per view, which is what the figure draws.

Five columns, one per assessed section, each the whole field: one bar per group, ordered by the assessors' score
so the column climbs to the best of them. Ours is orange. No group is dropped - a section with 86 groups draws 86.
"""
from __future__ import annotations

import csv
import datetime as dt
import html
import re
import shutil
import subprocess
import sys
import urllib.parse
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
DATA = OUT / "casp17_ranking.csv"
BASE = "https://predictioncenter.org/casp17/"

FONT = "Helvetica, Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif"
INK, MUTED, FIELD = "#1d1d1f", "#6e6e73", "#8e8e93"
ORANGE = "#D55E00"                                     # ours, as everywhere else in these figures
OURS = ("077", "634")                                  # RESIDUDES-X (server) and RESIDUDES (human)

# One request per leaderboard view. The multimer and hybrid CGIs take the form of their page; the ligand and EMA
# ones take their tab. Defaults everywhere else: phase 2, all target difficulties.
MULTI = dict(submitted="1", formula="assessors", diff_scheme="classic",
             t_easy="on", t_medium="on", t_hard="on", stage2="on")
VIEWS = [
    ("nonimmune", "leaderboard_multimer_nonimmune.cgi", {**MULTI, "model_type": "first", "gr_type": "all"}),
    ("nonimmune_server", "leaderboard_multimer_nonimmune.cgi", {**MULTI, "model_type": "first", "gr_type": "server_only"}),
    ("hybrid", "leaderboard_hybrid.cgi", {**MULTI, "model_type": "first", "gr_type": "all"}),
    ("immune", "leaderboard_multimer_immune.cgi", {**MULTI, "model_type": "first", "gr_type": "all"}),
    ("immune_server_best", "leaderboard_multimer_immune.cgi", {**MULTI, "model_type": "best", "gr_type": "server_only"}),
    ("ligands_pharma", "leaderboard_ligands.cgi", {"submitted": "1", "metric": "pose_grade", "subset": "pharma"}),
    ("ema_proteins", "leaderboard_ema.cgi", {"submitted": "1", "tab": "proteins", "scope": "combined", "category": "avg"}),
    ("ema_hybrids", "leaderboard_ema.cgi", {"submitted": "1", "tab": "hybrids", "scope": "casp"}),
]

# One row per section drawn here; the CSV beside this script holds every view read, drawn or not.
# One column per section drawn here; the CSV beside this script holds every view read, drawn or not.
# view, the title as its lines, and what the section held.
COLUMNS = [
    ("nonimmune", ["Protein complexes,", "non-immune"], "21 targets, first model"),
    ("hybrid", ["Protein\u2013nucleic acid", "complexes"], "5 targets, first model"),
    ("ema_hybrids", ["Accuracy estimation,", "protein\u2013nucleic acid", "complexes"], "4 targets"),
    ("ligands_pharma", ["Protein\u2013ligand complexes,", "pharmaceutical targets"], "109 poses"),
    ("ema_proteins", ["Accuracy estimation,", "protein complexes"], "59 targets"),
]

# --------------------------------------------------------------------------------------- reading the leaderboards
def clean(s: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", s)).split())


def fetch(cgi: str, params: dict) -> str:
    """One leaderboard view, through curl: the CGI answers the page its own tabs and radio buttons ask for."""
    r = subprocess.run(["curl", "-sS", "--max-time", "120", "--data", urllib.parse.urlencode(params), BASE + cgi],
                       capture_output=True, check=True)
    return r.stdout.decode("utf-8", "replace")


def parse(page: str) -> tuple[str, list[tuple]]:
    """-> the assessors' formula as the page prints it, and (rank, group, code, server, score, count) per group."""
    flat = " ".join(clean(re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", page, flags=re.S | re.I)).split())
    m = re.search(r"Assessors?'? formula[s]?\s*:\s*(.+?)(?:\s{2,}|# GR|Groups |$)", flat)
    rows = []
    for tr in re.finditer(r"<tr[^>]*>(.*?)</tr>", page, re.S | re.I):
        c = [clean(x) for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr.group(1), re.S | re.I)]
        if len(c) >= 5 and re.fullmatch(r"\d+\.", c[0]):
            rows.append((int(c[0][:-1]), c[1], c[2].split()[0], int(c[2].endswith("s")), float(c[4]), int(c[3])))
    return (m.group(1).strip() if m else ""), rows


def refresh() -> None:
    today = dt.date.today().isoformat()
    with open(DATA, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["view", "fetched", "formula", "rank", "group", "code", "server", "score", "count"])
        for key, cgi, params in VIEWS:
            formula, rows = parse(fetch(cgi, params))
            print(f"{key:20s} {len(rows):3d} groups")
            for rank, group, code, server, score, count in rows:
                w.writerow([key, today, formula, rank, group, code, server, score, count])


def load() -> tuple[dict, str]:
    rows = list(csv.DictReader(open(DATA)))
    by = defaultdict(list)
    for r in rows:
        r["rank"], r["score"], r["count"] = int(r["rank"]), float(r["score"]), int(r["count"])
        by[r["view"]].append(r)
    return by, rows[0]["fetched"]


# ------------------------------------------------------------------------------------------------- drawing it out
class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def text(self, x, y, s, *, size=22, weight="normal", fill=INK, anchor="middle", opacity=1.0):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        o = "" if opacity == 1.0 else f' opacity="{opacity}"'
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
                          f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{o} '
                          f'xml:space="preserve">{s}</text>')

    def line(self, x1, y1, x2, y2, *, stroke=MUTED, sw=2, dash=None, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = "" if opacity == 1.0 else f' opacity="{opacity}"'
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                          f'stroke-width="{sw}" stroke-linecap="round"{d}{o}/>')

    def circle(self, x, y, r, *, fill="none", stroke="none", sw=0, opacity=1.0):
        o = "" if opacity == 1.0 else f' opacity="{opacity}"'
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" '
                          f'stroke-width="{sw}"{o}/>')

    def rect(self, x, y, w, h, *, fill=INK, opacity=1.0):
        o = "" if opacity == 1.0 else f' opacity="{opacity}"'
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}"{o}/>')

    def save(self, path: Path):
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                        f'viewBox="0 0 {self.w} {self.h}"><rect width="{self.w}" height="{self.h}" fill="white"/>'
                        + "".join(self.parts) + "</svg>\n")


W, H = 1600, 690
PAD, GAP = 48, 26
COL_W = (W - 2 * PAD - 4 * GAP) / 5
TOP, CHART_H = 148, 252


def ordinal(k: int) -> str:
    return f"{k}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(0 if 11 <= k % 100 <= 13 else k % 10, 'th') }"


def column(s: Svg, x0: float, rows: list[dict], title: list[str], held: str) -> None:
    """One section, climbing left to right: a bar per group, up to the best, with ours orange."""
    n = len(rows)
    shown = sorted(rows, key=lambda r: -r["rank"])                      # the whole field, last place first: the climb
    mine = min((r for r in rows if r["code"] in OURS), key=lambda r: r["rank"])
    lo = min(0.0, min(r["score"] for r in shown))
    hi = max(r["score"] for r in shown)

    for i, line in enumerate(title):
        s.text(x0, TOP + i * 26, line, size=21, weight="bold", anchor="start")
    s.text(x0, TOP + 86, ordinal(mine["rank"]), size=34, weight="bold", fill=ORANGE, anchor="start")
    s.text(x0, TOP + 112, f"of {n} groups", size=19, fill=MUTED, anchor="start")

    top, bot = TOP + 146, TOP + 146 + CHART_H
    pitch = COL_W / len(shown)
    bw = max(min(pitch - max(1.6, pitch * 0.3), 13), 1.6)

    def by(score):
        return bot - CHART_H * (score - lo) / ((hi - lo) or 1.0)

    zero = by(0.0)
    for i, r in enumerate(shown):
        w = bw if r is not mine else max(bw, 5.0)       # ours stays in its place; it is only made easy to find
        x = x0 + i * pitch + (pitch - w) / 2
        y1, y2 = sorted((zero, by(r["score"])))
        s.rect(x, y1, w, max(y2 - y1, 1.5), fill=ORANGE if r is mine else "#d2d2d7")
    s.line(x0 - 4, zero, x0 + COL_W + 4, zero, stroke=FIELD, sw=1.5, opacity=0.6)
    if lo < 0:                                          # a section where groups score below the field average
        s.text(x0 - 8, zero + 6, "0", size=17, fill=MUTED, anchor="end")

    s.text(x0, bot + 34, f"all {n} groups, worst to best", size=18, fill=MUTED, anchor="start")
    s.text(x0, bot + 56, held, size=18, fill=MUTED, anchor="start")


def draw(by: dict, fetched: str) -> Svg:
    s = Svg(W, H)
    s.text(PAD, 54, "RESIDUDES in the CASP17 assessment", size=33, weight="bold", anchor="start")
    s.text(PAD, 88, "Every group that entered a section, by that section's assessors' formula, climbing to the "
                    "best of them. Orange is ours.", size=20, anchor="start", fill=MUTED)
    for i, (view, title, held) in enumerate(COLUMNS):
        column(s, PAD + i * (COL_W + GAP), by[view], title, held)
    s.text(PAD, H - 24, f"Scores as published at predictioncenter.org/casp17 (leaderboards, assessors' formula; "
                        f"read {fetched}). Each section is scored on its own measures.",
           size=19, anchor="start", fill=MUTED)
    return s


def main() -> None:
    if "--fetch" in sys.argv:
        refresh()
    by, fetched = load()
    svg = OUT / "casp17_ranking.svg"
    draw(by, fetched).save(svg)
    print("wrote", svg)
    if shutil.which("rsvg-convert"):
        png = svg.with_suffix(".png")
        subprocess.run(["rsvg-convert", "-w", str(W), "-o", str(png), str(svg)], check=True)
        print("wrote", png)
    else:
        print("rsvg-convert not found: the PNG beside the SVG is the one in the README")


if __name__ == "__main__":
    main()
