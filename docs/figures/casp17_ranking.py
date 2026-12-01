#!/usr/bin/env python3
"""Draw where groups 077/634 stand in the CASP17 assessment, as SVG (stdlib only), rasterised with rsvg-convert.

    python3 docs/figures/casp17_ranking.py            # draw from casp17_ranking.csv
    python3 docs/figures/casp17_ranking.py --fetch    # re-read the leaderboards first, then draw

The numbers are the Prediction Center's own: every group's score in the leaderboard of its section under the
**assessors' formula** (the tab beside the single-measure one). Nothing here is recomputed from the per-model
scores - the formula's Z-scores depend on the field a target was scored against, so the published leaderboard is
the only faithful source. `--fetch` asks each leaderboard CGI for one view and writes `casp17_ranking.csv`: one
row per group per view, which is what the figure draws. Each view is the page's own default (the checked radio
and the active tab), and the rank drawn is the row order of that page, which its "Rank" column agrees with: for
the EMA sections a single Rank, for the structure sections `Rank SUM (>-2.0)`. Those tables publish three further
orderings (AVG z, and both with negative z set to 0) that place us elsewhere - monomers 21st by the default sort
is 16th, 20th or 31st under the others - so the sort is part of what the figure states, not a detail.

One axis per section entered, seven of them, every one the Prediction Center assessed us in. On each axis that
section's whole field is laid out from its last-placed group at the centre to its leading group at the outer edge,
and the ray is where we stand in it. Nothing is comparable between axes but that standing: each section has its
own assessors' formula, its own targets and its own field. Colour groups the sections into what they assess -
structure prediction, ligand poses, accuracy estimation.
"""
from __future__ import annotations

import csv
import datetime as dt
import math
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
OURS = ("077", "634")                                  # RESIDUDES-X (server) and RESIDUDES (human)
# one colour per kind of section, so the dial reads as three groups of axes (Okabe-Ito, safe for colour vision)
KIND = {"prediction": "#D55E00", "ligand": "#009E73", "ema": "#0072B2"}
GRID, GRID_FAINT, ENVELOPE = "#d2d2d7", "#ebebef", "#6e6e73"

# One request per leaderboard view. The multimer and hybrid CGIs take the form of their page; the ligand and EMA
# ones take their tab. Defaults everywhere else: phase 2, all target difficulties.
MULTI = dict(submitted="1", formula="assessors", diff_scheme="classic",
             t_easy="on", t_medium="on", t_hard="on", stage2="on")
# The monomer page names its difficulty boxes tbm / tbmfm / fm, not the multimer page's t_easy / t_medium /
# t_hard. Sending the multimer names left the CGI to pick its own subset: 24 targets over 92 groups and 21st,
# where the page's own default view is 39 targets over 98 groups and 14th (checked against the site 2026-12-02).
MONO = dict(submitted="1", formula="assessors", diff_scheme="classic",
            tbm="on", tbmfm="on", fm="on", asformula="casp17")
VIEWS = [
    ("monomers", "leaderboard_monomers.cgi", {**MONO, "model_type": "first", "gr_type": "all"}),
    ("monomers_server", "leaderboard_monomers.cgi", {**MONO, "model_type": "first", "gr_type": "server_only"}),
    ("nonimmune", "leaderboard_multimer_nonimmune.cgi", {**MULTI, "model_type": "first", "gr_type": "all"}),
    ("nonimmune_server", "leaderboard_multimer_nonimmune.cgi", {**MULTI, "model_type": "first", "gr_type": "server_only"}),
    # first model, as every other structure section here; the hybrid page alone defaults to "best"
    ("hybrid", "leaderboard_hybrid.cgi", {**MULTI, "model_type": "first", "gr_type": "all"}),
    ("immune", "leaderboard_multimer_immune.cgi", {**MULTI, "model_type": "first", "gr_type": "all"}),
    ("immune_server_best", "leaderboard_multimer_immune.cgi", {**MULTI, "model_type": "best", "gr_type": "server_only"}),
    ("ligands_pharma", "leaderboard_ligands.cgi", {"submitted": "1", "metric": "pose_grade", "subset": "pharma"}),
    ("ligands_incidental", "leaderboard_ligands.cgi", {"submitted": "1", "metric": "pose_grade", "subset": "incidental"}),
    # Both EMA tabs on the same scope: "Combined" is CASP models plus the MassiveFold decoys. The page's own
    # default is "CASP"; the two tabs were on different scopes until 2026-12-02, which made them incomparable.
    ("ema_proteins", "leaderboard_ema.cgi", {"submitted": "1", "tab": "proteins", "scope": "combined", "category": "avg"}),
    ("ema_hybrids", "leaderboard_ema.cgi", {"submitted": "1", "tab": "hybrids", "scope": "combined"}),
]

# One axis per section drawn here; the CSV beside this script holds every view read, drawn or not. Every section
# we were assessed in is an axis - the two we placed worst in as much as the three we led. The RNA leaderboards
# also list us, but only for the nucleic-acid chains of the hybrid targets: no RNA-only target was entered, so
# they are not sections of ours and are not drawn.
# view, the title, what the leaderboard row's count counts, and which kind of section it is (-> colour).
AXES = [
    ("monomers", "Monomers", "targets", "prediction"),
    ("nonimmune", "Protein complexes, non-immune", "targets", "prediction"),
    ("immune", "Antibody\u2013antigen complexes", "targets", "prediction"),
    ("hybrid", "Protein\u2013nucleic acid complexes", "targets", "prediction"),
    ("ligands_pharma", "Ligands, pharmaceutical", "poses", "ligand"),
    ("ligands_incidental", "Ligands, incidental", "poses", "ligand"),
    ("ema_proteins", "EMA, protein complexes", "targets, combined", "ema"),
    ("ema_hybrids", "EMA, protein\u2013nucleic acid", "targets, combined", "ema"),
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
    """-> the assessors' formula as the page prints it, and (rank, group, code, server, score, count) per group.

    Every leaderboard prints its rank in column 5, beside the score column 4 it sorts by; that is the rank taken.
    It is not always the row number: groups that tie share a rank, so the ligand page puts 077 and 634 both at
    27 on rows 27 and 30.
    """
    flat = " ".join(clean(re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", page, flags=re.S | re.I)).split())
    m = re.search(r"Assessors?'? formula[s]?\s*:\s*(.+?)(?:\s{2,}|# GR|Groups |$)", flat)
    rows = []
    for tr in re.finditer(r"<tr[^>]*>(.*?)</tr>", page, re.S | re.I):
        c = [clean(x) for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr.group(1), re.S | re.I)]
        if len(c) >= 5 and re.fullmatch(r"\d+\.", c[0]):
            rank = int(c[5]) if len(c) > 5 and re.fullmatch(r"\d+", c[5]) else int(c[0][:-1])
            rows.append((rank, c[1], c[2].split()[0], int(c[2].endswith("s")), float(c[4]), int(c[3])))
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

    def poly(self, pts, *, fill="none", stroke="none", sw=0, dash=None, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = "" if opacity == 1.0 else f' opacity="{opacity}"'
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.parts.append(f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
                          f'stroke-linejoin="round"{d}{o}/>')

    def rich(self, x, y, runs, *, anchor="middle"):
        """One line of text whose parts differ in size or colour - the placing and what it was scored over."""
        def esc(t): return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        spans = "".join(f'<tspan font-size="{sz}" font-weight="{w}" fill="{f}">{esc(t)}</tspan>' for t, sz, w, f in runs)
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{runs[0][1]}" '
                          f'text-anchor="{anchor}" xml:space="preserve">{spans}</text>')

    def save(self, path: Path):
        path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                        f'viewBox="0 0 {self.w} {self.h}"><rect width="{self.w}" height="{self.h}" fill="white"/>'
                        + "".join(self.parts) + "</svg>\n")


W, H = 1500, 860
PAD = 48
CX, CY, R = 750, 455, 230                               # the dial: its centre, and the radius of the leading group
LBL = 30                                                # radial room left between a vertex and its label
PODIUM = 2                                              # a placing this good is drawn heavier


def ordinal(k: int) -> str:
    return f"{k}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(0 if 11 <= k % 100 <= 13 else k % 10, 'th') }"


def bearing(k: int) -> tuple[float, float]:
    """Unit vector of axis k: the first points up, the rest follow clockwise."""
    a = -math.pi / 2 + 2 * math.pi * k / len(AXES)
    return math.cos(a), math.sin(a)


def grid(frac: float) -> list[tuple[float, float]]:
    """The grid polygon at this fraction of the way out."""
    return [(CX + R * frac * c, CY + R * frac * s) for c, s in (bearing(k) for k in range(len(AXES)))]


def standing(rows: list[dict]) -> tuple[dict, int, float]:
    """-> our best row in this field, how many groups the field holds, and how far out that puts us."""
    n = len(rows)
    mine = min((r for r in rows if r["code"] in OURS), key=lambda r: r["rank"])
    return mine, n, (n - mine["rank"]) / ((n - 1) or 1)      # 1.0 is the leading group, 0.0 the last


def dial(s: Svg, reach: list[tuple]) -> None:
    """The eight sections as one figure: the grid is every field, the filled shape is where we sit in them."""
    for frac in (0.25, 0.75):
        s.poly(grid(frac), stroke=GRID_FAINT, sw=1.5)
    s.poly(grid(0.50), stroke=GRID, sw=1.5, dash="5 7")
    s.poly(grid(1.00), stroke=GRID, sw=2)
    for k in range(len(AXES)):
        c, d = bearing(k)
        s.line(CX, CY, CX + R * c, CY + R * d, stroke=GRID_FAINT, sw=1.5)

    n = len(AXES)
    pts = [(CX + R * f * c, CY + R * f * d) for (_, _, f), (c, d) in zip(reach, map(bearing, range(n)))]
    mid = [((pts[k][0] + pts[(k + 1) % n][0]) / 2, (pts[k][1] + pts[(k + 1) % n][1]) / 2) for k in range(n)]
    for k, (_, _, _, kind) in enumerate(AXES):          # one wedge an axis: half an edge either side of its vertex
        podium = reach[k][0]["rank"] <= PODIUM
        s.poly([(CX, CY), mid[(k - 1) % n], pts[k], mid[k]], fill=KIND[kind], opacity=0.34 if podium else 0.15)
    s.poly(pts, stroke=ENVELOPE, sw=1.8)
    for k, ((x, y), (_, _, _, kind)) in enumerate(zip(pts, AXES)):
        s.circle(x, y, 9 if reach[k][0]["rank"] <= PODIUM else 6, fill=KIND[kind])

    for k, ((_, title, unit, kind), (mine, nn, _)) in enumerate(zip(AXES, reach)):
        c, d = bearing(k)
        x, y = CX + (R + LBL) * c, CY + (R + LBL) * d
        anchor = "start" if c > 0.1 else "end" if c < -0.1 else "middle"
        base = y if d < -0.75 else y + 64 if d > 0.75 else y + 32      # the block sits above, below or astride
        podium = mine["rank"] <= PODIUM
        s.text(x, base - 36, title, size=20, weight="bold", anchor=anchor)
        s.rich(x, base, [(f"{ordinal(mine['rank'])} of {nn}", 30 if podium else 22, "bold", KIND[kind]),
                         (f"  \u00b7  {mine['count']} {unit}", 16, "normal", MUTED)], anchor=anchor)


def draw(by: dict, fetched: str) -> Svg:
    s = Svg(W, H)
    s.text(PAD, 56, "RESIDUDES in the CASP17 assessment", size=33, weight="bold", anchor="start")
    s.text(PAD, 92, "Each axis is its section's whole field: centre last, dashed ring the median, outer edge the group "
                    "that led it. Prediction, ligand and EMA in their own colours.", size=19, anchor="start", fill=MUTED)
    dial(s, [standing(by[view]) for view, _, _, _ in AXES])
    s.text(PAD, H - 46, f"Leaderboards at predictioncenter.org/casp17: each section's assessors' formula, first model, "
                        f"and the rank each table prints (structure sections: summed z); read {fetched}.",
           size=16, anchor="start", fill=MUTED)
    s.text(PAD, H - 22, "The better of our two entries at every axis \u2014 RESIDUDES-X (077, server) and RESIDUDES "
                        "(634, human). EMA on the Combined scope: CASP models and MassiveFold decoys.",
           size=16, anchor="start", fill=MUTED)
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
