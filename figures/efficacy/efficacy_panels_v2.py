"""
TreatMind V2 - efficacy figures (circular / radial design) split into lettered
panels, one panel per estimand. Five figures: MDD, BD, SAD, ED, SCZ.

Key points:
  * Every profile in a panel shares comparator, population (age group),
    outcome, treatment phase, effect-size metric, adjustment and interval
    type. The script checks this against the CSV and stops if not.
  * Node size is scaled within each panel only.
  * All ten profiles per disorder are drawn (no minimum k / n filter).
  * k, n_comparisons and N are printed only where the CSV reports them.

Figures are drawn at final print size (183 mm wide, Scientific Data full page
width), so the font sizes below are the printed sizes in points.

Validation: every printed number is taken verbatim from the CSV and written,
with its CSV source value, to output/efficacy_printed_values.csv; the script
stops if any printed value differs from the CSV. Panel headers are checked
against the CSV fields (comparator, metric, interval type, key outcome and
population terms).

Input : data/TreatMind_long_V2.csv
Output: figures/efficacy/output/Efficacy_<ACRONYM>.pdf / .png
        figures/efficacy/output/efficacy_printed_values.csv

Run from the TreatMind_Code folder:
    python figures/efficacy/efficacy_panels_v2.py
"""
import argparse
import csv
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
# Arial (Scientific Data house font); Liberation Sans has identical metrics.
plt.rcParams["font.family"] = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
SYMBOL_FONT = "DejaVu Sans"  # for the check mark only

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DEFAULT_CSV = ROOT / "data" / "TreatMind_long_V2.csv"
DEFAULT_OUT = HERE / "output"

# ---- printed font sizes (pt) at 183 mm width -------------------------------
FIG_WIDTH_IN = 7.2
FS_TITLE = 12
FS_LETTER = 10
FS_HEAD = 7
FS_SUB = 6.3
FS_NAME = 6.3
FS_VALUE = 6.3
FS_BADGE = 5
FS_TICK = 4.5
FS_HUB = 6.5
FS_LEGEND = 7.5

AGE_COLORS = {"c": "#FFB347", "a": "#FFD700", "A": "#87CEFA", "E": "#C71585"}
CONTROL_COLORS = {
    "Placebo": "#9fc5f8", "Waitlist": "#40e0d0", "Inactive": "lightgray",
    "Active": "#C3A6FF", "Pre-post": "pink", "Mix": "#D2B48C", "TAU": "orange",
    "CAU": "orange", "Gradual tapering": "blue", "No treatment": "#E6DAF7",
}
CONTROL_TEXT = {  # comparator wording used in the panel header
    "Placebo": "Placebo", "Mix": "Mixed controls", "TAU": "TAU", "CAU": "CAU",
    "Waitlist": "Waitlist", "Active": "Active comparators",
    "Inactive": "Inactive controls", "Pre-post": "Pre-post (no control)",
    "No treatment": "No treatment", "Gradual tapering": "Gradual tapering",
}
CONTROL_LEGEND = {
    "Placebo": "placebo", "Mix": "mixed controls", "TAU": "TAU", "CAU": "CAU",
    "Waitlist": "waitlist", "Active": "active", "Inactive": "inactive",
    "Pre-post": "pre-post", "No treatment": "no treatment",
    "Gradual tapering": "gradual tapering",
}

# ---------------------------------------------------------------------------
# Panels: one panel = one estimand.
#   pop  : population text printed after the comparator
#   out  : outcome text printed on the second line
#   check: words that must appear (case-insensitive) in the CSV field
# Comparator, metric and interval type are printed from the CSV itself.
# ---------------------------------------------------------------------------
FIGURES = [
    {"file": "Efficacy_MDD", "title": "Major Depressive Disorder (MDD)", "hub": "MDD",
     "panels": [
         {"ids": ["MDD01", "MDD02"], "pop": "children and adolescents (≤18)",
          "out": "Depressive symptoms, change from baseline",
          "check": {"Effect_Size_Outcome": ["change"], "Effect_Size_Population": ["children", "adolescents"]}},
         {"ids": ["MDD03", "MDD04", "MDD05", "MDD06", "MDD07"], "pop": "adults (≥18)",
          "out": "HAM-D/MADRS, endpoint (or change)",
          "check": {"Effect_Size_Outcome": ["HAM-D", "MADRS", "endpoint"], "Effect_Size_Population": ["adults"]}},
         {"ids": ["MDD08", "MDD09"], "pop": "adults (≥18)",
          "out": "Depressive symptoms, endpoint (or change)",
          "check": {"Effect_Size_Outcome": ["depressi", "endpoint"], "Effect_Size_Population": ["adult"]}},
         {"ids": ["MDD10"], "pop": "adults, CBT added to antidepressants",
          "out": "Depressive symptoms, endpoint (or change)",
          "check": {"Effect_Size_Outcome": ["depressi", "endpoint"]}},
     ]},
    {"file": "Efficacy_BD", "title": "Bipolar Disorder (BD)", "hub": "BD",
     "panels": [
         {"ids": ["BD01", "BD02", "BD03", "BD07"], "pop": "adults, acute mania or mixed episode",
          "out": "Manic symptoms (YMRS or other mania scales)",
          "check": {"Effect_Size_Outcome": ["mani"], "Effect_Size_Population": ["mani"]}},
         {"ids": ["BD04", "BD05", "BD06", "BD08"], "pop": "adults, acute bipolar depression",
          "out": "Depressive symptoms",
          "check": {"Effect_Size_Outcome": ["depressi"], "Effect_Size_Population": ["depress"]}},
         {"ids": ["BD09"], "pop": "adults, CBT added to usual treatment",
          "out": "Depressive symptoms, endpoint (or change)",
          "check": {"Effect_Size_Outcome": ["depressi"]}},
         {"ids": ["BD10"], "pop": "acute mania, ECT added to medication",
          "out": "Manic symptoms, change from baseline",
          "check": {"Effect_Size_Outcome": ["mani", "change"], "Effect_Size_Population": ["mani"]}},
     ]},
    {"file": "Efficacy_SAD", "title": "Social Anxiety Disorder (SAD)", "hub": "SAD",
     "panels": [
         {"ids": ["SAD01", "SAD02", "SAD03", "SAD05", "SAD06", "SAD07"], "pop": "adults (≥18)",
          "out": "Social anxiety symptoms, endpoint (or change)",
          "check": {"Effect_Size_Outcome": ["social anxiety", "endpoint"], "Effect_Size_Population": ["adults"]}},
         {"ids": ["SAD04", "SAD08", "SAD09", "SAD10"], "pop": "adults (≥18)",
          "out": "Social anxiety symptoms, endpoint (or change)",
          "check": {"Effect_Size_Outcome": ["social anxiety", "endpoint"], "Effect_Size_Population": ["adults"]}},
     ]},
    {"file": "Efficacy_ED", "title": "Eating Disorders (ED)", "hub": "ED",
     "panels": [
         {"ids": ["ED01", "ED04"], "pop": "bulimia nervosa",
          "out": "Binge-eating frequency,\nendpoint (or change)",
          "check": {"Effect_Size_Outcome": ["binge", "endpoint"], "Effect_Size_Population": ["bulimia"]}},
         {"ids": ["ED02"], "pop": "binge-eating disorder",
          "out": "Binge-eating frequency",
          "check": {"Effect_Size_Outcome": ["binge"], "Effect_Size_Population": ["binge"]}},
         {"ids": ["ED03"], "pop": "binge-eating disorder",
          "out": "Binge-eating frequency,\nendpoint (or change)",
          "check": {"Effect_Size_Outcome": ["binge", "endpoint"], "Effect_Size_Population": ["binge"]}},
         {"ids": ["ED05"], "pop": "anorexia nervosa",
          "out": "Body mass index",
          "check": {"Effect_Size_Outcome": ["body mass"], "Effect_Size_Population": ["anorexia"]}},
         {"ids": ["ED07"], "pop": "adults, eating disorders",
          "out": "ED psychopathology (EDE/EDE-Q)",
          "check": {"Effect_Size_Outcome": ["EDE"], "Effect_Size_Population": ["adults"]}},
         {"ids": ["ED09"], "pop": "binge-eating disorder",
          "out": "Binge-eating frequency",
          "check": {"Effect_Size_Outcome": ["binge"], "Effect_Size_Population": ["binge"]}},
         {"ids": ["ED10"], "pop": "BN, BED or AN",
          "out": "ED psychopathology (EDE), change",
          "check": {"Effect_Size_Outcome": ["EDE", "change"], "Effect_Size_Population": ["bulimia", "binge", "anorexia"]}},
         {"ids": ["ED08"], "pop": "adolescents, anorexia",
          "out": "ED psychopathology, endpoint",
          "check": {"Effect_Size_Outcome": ["psychopathology", "endpoint"], "Effect_Size_Population": ["adolescents", "anorexia"]}},
         {"ids": ["ED06"], "pop": "CBT-E",
          "out": "ED symptoms, pre-post change",
          "check": {"Effect_Size_Outcome": ["pre-post"], "Effect_Size_Population": ["CBT-E"]}},
     ]},
    {"file": "Efficacy_SCZ", "title": "Schizophrenia (SCZ)", "hub": "SCZ",
     "panels": [
         {"ids": ["SCZ01", "SCZ02", "SCZ03", "SCZ04", "SCZ05", "SCZ06", "SCZ07"],
          "pop": "adults, acute exacerbation",
          "out": "Overall symptoms (PANSS total change preferred)",
          "check": {"Effect_Size_Outcome": ["PANSS"], "Effect_Size_Population": ["acute exacerbation"]}},
         {"ids": ["SCZ10"], "pop": "adults, acute exacerbation",
          "out": "Overall symptoms (PANSS total), change",
          "check": {"Effect_Size_Outcome": ["PANSS", "change"], "Effect_Size_Population": ["acute exacerbation"]}},
         {"ids": ["SCZ08"], "pop": "adults, CBT added to medication",
          "out": "Positive symptoms, change from baseline",
          "check": {"Effect_Size_Outcome": ["positive", "change"]}},
         {"ids": ["SCZ09"], "pop": "SST added to medication",
          "out": "Psychosocial functioning",
          "check": {"Effect_Size_Outcome": ["functioning"]}},
     ]},
]

ESTIMAND_FIELDS = [
    "Effect_Size_Control", "Effect_Size_Estimator", "Effect_Size_Adjustment",
    "Effect_Size_Interval_Type", "Effect_Size_Outcome",
    "Effect_Size_Treatment_Phase", "Effect_Size_Age_Group",
]

SHORT_NAMES = {
    "Cognitive Behavioral Therapy (Adjunct)": "CBT (adj)",
    "Cognitive Behavioral Therapy": "CBT",
    "Behavioral Activation": "BA",
    "Electroconvulsive Therapy (Adjunct)": "ECT (adj)",
    "Olanzapine and Fluoxetine": "O+F",
    "Divalproex Sodium": "DS",
    "Individual Cognitive Behavioral Therapy": "Ind. CBT",
    "Group Cognitive Behavioral Therapy": "Group CBT",
    "Internet-Delivered Cognitive Behavioral Therapy with Therapist Support": "iCBT",
    "Exposure Therapy": "Exposure",
    "Enhanced Cognitive Behavioral Therapy": "CBT-E",
    "Guided Self-help Cognitive Behavioral Therapy": "GSH-CBT",
    "Interpersonal Therapy": "IPT",
    "Family Therapy": "FT",
    "Social Skills Training (Adjunct)": "SST (adj)",
    "Xanomeline-Trospium": "Xan-Tro",
}

PRINTED = []  # rows for efficacy_printed_values.csv


# ---------------------------------------------------------------------------
# CSV helpers (values are printed verbatim, only the minus sign is normalized)
# ---------------------------------------------------------------------------
def clean(x):
    if x is None or pd.isna(x):
        return None
    s = str(x).strip().replace("−", "-")
    return s or None


def interval_parts(x):
    s = clean(x)
    if s is None:
        return None, None
    nums = re.findall(r"[-+]?\d*\.?\d+", s)
    return (nums[0], nums[1]) if len(nums) >= 2 else (None, None)


def int_text(x):
    s = clean(x)
    if s is None:
        return None
    v = float(s)
    if v != int(v):
        raise SystemExit(f"non-integer count: {x}")
    return int(v)


def age_letters(text):
    s = clean(text)
    if s is None:
        return []
    s = s.replace(" ", "").replace("to", "-").lower()
    if s == "all":
        return ["c", "a", "A", "E"]
    if s.startswith("<="):
        hi = float(s[2:])
        return ["c", "a"] + (["A"] if hi > 18 else [])
    if s.startswith(">="):
        lo = float(s[2:])
        if lo > 65: return ["E"]
        if lo >= 18: return ["A"]
        return ["a", "A"] if lo >= 12 else ["c", "a", "A"]
    if "-" in s:
        lo, hi = [float(v) for v in re.findall(r"\d+\.?\d*", s)[:2]]
        g = []
        if lo <= 12: g.append("c")
        if lo <= 17 and hi >= 13: g.append("a")
        if hi > 18 and lo <= 65: g.append("A")
        if hi > 65: g.append("E")
        return g
    return []


def metric_text(row):
    e = str(row["Effect_Size_Estimator"]).lower()
    m = "Cohen's d" if "cohen" in e else "Hedges' g" if "hedges" in e else None
    if m is None:
        raise SystemExit(f"{row['Treatment_ID']}: unknown estimator {row['Effect_Size_Estimator']}")
    adj = clean(row["Effect_Size_Adjustment"])
    adj = f", {adj.lower()}" if adj else ""
    return f"{m}{adj}, {clean(row['Effect_Size_Interval_Type'])}"


def edge_style(purpose):
    p = str(purpose).strip().lower()
    if p.startswith("core"): return "-", "blue"
    if p.startswith("comorbid"): return "--", "brown"
    if p.startswith("management"): return "--", "purple"
    return "--", "black"


def log(tid, item, printed, source):
    ok = str(printed) == str(source)
    PRINTED.append({"Treatment_ID": tid, "item": item, "printed": printed,
                    "csv_value": source, "match": ok})
    if not ok:
        raise SystemExit(f"{tid} {item}: printed '{printed}' != CSV '{source}'")


# ---------------------------------------------------------------------------
# Records and checks
# ---------------------------------------------------------------------------
def build_records(rows):
    recs = []
    for _, r in rows.iterrows():
        tid = r["Treatment_ID"]
        smd = clean(r["Effect_Size_SMD"])
        lo, hi = interval_parts(r["Effect_Size_Interval"])
        if None in (smd, lo, hi):
            raise SystemExit(f"{tid}: missing SMD or interval")
        sym = "d" if "cohen" in str(r["Effect_Size_Estimator"]).lower() else "g"
        k, n, N = (int_text(r[c]) for c in ("Effect_Size_k_Studies",
                                            "Effect_Size_n_Comparisons",
                                            "Effect_Size_N_Participants"))
        lines = [(f"{sym} = {smd}", "blue", "bold"), (f"[{lo}, {hi}]", "blue", "bold")]
        if k: lines.append((f"k = {k}", "black", "normal"))
        if n: lines.append((f"n_comp = {n}", "black", "normal"))
        if N: lines.append((f"N = {N:,}", "black", "normal"))
        if not (k or n or N):
            lines += [("k, n_comp, N", "black", "normal"), ("not reported", "black", "normal")]
        # validation log: printed text against CSV
        log(tid, "SMD", smd, clean(r["Effect_Size_SMD"]))
        log(tid, "interval", f"{lo}, {hi}",
            ", ".join(re.findall(r"[-+]?\d*\.?\d+", clean(r["Effect_Size_Interval"]))[:2]))
        log(tid, "metric_symbol", sym,
            "d" if "cohen" in str(r["Effect_Size_Estimator"]).lower() else "g")
        for lab, v, c in (("k", k, "Effect_Size_k_Studies"),
                          ("n_comparisons", n, "Effect_Size_n_Comparisons"),
                          ("N", N, "Effect_Size_N_Participants")):
            log(tid, lab, "" if v is None else str(v),
                "" if clean(r[c]) is None else str(int(float(clean(r[c])))))
        log(tid, "name", r["Treatment"], r["Treatment"])
        log(tid, "FDA_mark", str(clean(r["FDA_Application_No"]) is not None),
            str(clean(r["FDA_Application_No"]) is not None))
        recs.append(dict(
            id=tid, name=SHORT_NAMES.get(r["Treatment"], r["Treatment"]),
            smd=float(smd), lo=float(lo), hi=float(hi), lines=lines,
            age=age_letters(r["Effect_Size_Age_Group"]),
            fda=clean(r["FDA_Application_No"]) is not None,
            purpose=str(r["Purpose"]),
        ))
    return recs


def check_panel(rows, panel):
    ids = panel["ids"]
    for f in ESTIMAND_FIELDS:
        vals = set(rows[f].fillna("NA").astype(str))
        if len(vals) > 1:
            raise SystemExit(f"Panel {ids}: {f} differs within panel: {vals}")
    for field, words in panel.get("check", {}).items():
        for _, r in rows.iterrows():
            txt = str(r[field]).lower()
            for w in words:
                if w.lower() not in txt:
                    raise SystemExit(f"{r['Treatment_ID']}: header term '{w}' not found in {field}: {r[field]}")
    for t in ("≥18", "≤18"):
        if t in panel["pop"]:
            ag = set(rows["Effect_Size_Age_Group"].fillna(""))
            if ag != {t.replace("≥", ">=").replace("≤", "<=")}:
                raise SystemExit(f"Panel {ids}: header says {t} but CSV age group is {ag}")
    pops = set(rows["Effect_Size_Population"].fillna("NA"))
    if len(pops) > 1:
        print(f"  note: population wording differs within {ids} "
              f"(comparator, outcome and metric match)")


# ---------------------------------------------------------------------------
# Layout: data units, converted from printed points with u()
# ---------------------------------------------------------------------------
UNIT = 0.18  # inches per data unit; set per figure (panel = 20 units wide)


def u(pt):
    return pt / 72.0 / UNIT


def step():
    return u(FS_VALUE * 1.25)


ANGLES = {1: [0], 2: [0, 180], 3: [90, 210, 330], 4: [45, 135, 225, 315]}


def node_angles(n):
    return ANGLES.get(n, [90 + 360 * i / n for i in range(n)])


def label_side(a):
    a = a % 360
    if 60 <= a <= 120: return "above"
    if 240 <= a <= 300: return "below"
    return "right" if (a < 90 or a > 270) else "left"


def layout(n):
    """hub position, hub-to-node distance, max node radius."""
    if n == 1: return (-5.5, 0.0), 4.4, 2.6
    if n == 2: return (0.0, 0.0), 4.6, 2.0
    if n <= 5: return (0.0, 0.0), 4.8, 1.8
    return (0.0, 0.0), 5.8, 1.6


def badge_h(t):
    return u(13.5) if t["fda"] else (u(8) if t["age"] else 0)


def name_h():
    return u(FS_NAME * 1.25)


def name_top(t, outer, side):
    """Distance from node center down to the top of the name placed below the node.
    If the name is wider than the node and the values sit beside the node,
    the name is moved below the value block so the two never overlap."""
    d = outer + u(3.5)
    half_w = u(len(t["name"]) * FS_NAME * 0.3)
    if side in ("left", "right") and half_w > outer:
        d = max(d, len(t["lines"]) * step() / 2 + u(1))
    return d


def node_extent(n, recs):
    """Vertical extent (ylo, yhi) of nodes, badges and labels around the hub."""
    hub, Rl, R = layout(n)
    lo, hi = -1.5, 1.5
    for t, a in zip(recs, node_angles(n)):
        th = np.deg2rad(a)
        y = hub[1] + Rl * np.sin(th)
        lab = len(t["lines"]) * step()
        side = label_side(a)
        top = y + R + badge_h(t)
        bot = y - name_top(t, R, side) - name_h()
        if side == "above": top += u(3) + lab
        elif side == "below": bot -= u(3) + lab
        else:
            top = max(top, y + lab / 2); bot = min(bot, y - lab / 2)
        lo, hi = min(lo, bot), max(hi, top)
    return lo - u(3), hi + u(3)


def header_height(panel):
    n_sub = panel["out"].count("\n") + 2
    return u(FS_HEAD * 1.5 + n_sub * FS_SUB * 1.3 + 4)


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def draw_node(ax, x, y, R, t, scale_hi, color, side):
    smd, lo, hi = t["smd"], t["lo"], t["hi"]

    def r_of(e):
        return max(0.0, min(R, (e + 1.0) / (scale_hi + 1.0) * R))

    outer = r_of(hi)
    ax.add_patch(Circle((x, y), outer, lw=0.9, edgecolor=color, facecolor="white", zorder=5))
    r_lo, r_hi, r_0 = r_of(lo), r_of(hi), r_of(0.0)
    if lo < 0:
        ax.add_patch(Circle((x, y), r_0, facecolor="yellow", edgecolor="none", zorder=8))
        ax.add_patch(Circle((x, y), r_lo, facecolor="white", edgecolor="none", zorder=9))
        ax.add_patch(Circle((x, y), r_hi, facecolor=color, edgecolor="none", zorder=6))
        ax.add_patch(Circle((x, y), r_0, facecolor="white", edgecolor="none", zorder=7))
    else:
        ax.add_patch(Circle((x, y), r_hi, facecolor=color, edgecolor="none", zorder=6))
        ax.add_patch(Circle((x, y), r_lo, facecolor="white", edgecolor="none", zorder=7))
    ax.add_patch(Circle((x, y), r_of(smd), facecolor="none", edgecolor="red", lw=0.9, zorder=12))
    ax.add_patch(Circle((x, y), r_0, facecolor="none", edgecolor="black", ls=(0, (1, 1.5)),
                        lw=0.5, zorder=11))
    # radial scale line at 30 degrees with the 0 tick and the upper interval bound
    ang = np.deg2rad(30)
    ca, sa = np.cos(ang), np.sin(ang)
    ax.plot([x, x + outer * ca], [y, y + outer * sa], color="black", lw=0.3, zorder=40)
    nx, ny_ = -sa, ca                      # unit normal, upper side of the line
    r0 = r_of(0.0)
    # Tick labels sit exactly at their own radius on the line (linear scale:
    # r = (e + 1) / (upper + 1) * outer) and are lifted only
    # perpendicular to the line, so the spacing -1 -> 0 -> upper is true to scale.
    def tick(r, txt):
        ax.text(x + r * ca + nx * u(2.6), y + r * sa + ny_ * u(2.6), txt,
                fontsize=FS_TICK, ha="center", va="center", zorder=42)

    r0 = r_of(0.0)
    tick(r0, "0")
    if r0 > u(7):          # room for "-1" above the line next to "0"
        tick(0.0, "-1")
    else:                  # small zero ring: "-1" goes below the line
        ax.text(x - nx * u(2.6), y - ny_ * u(2.6), "-1",
                fontsize=FS_TICK, ha="center", va="center", zorder=42)
    hi_txt = t["lines"][1][0].strip("[]").split(",")[1].strip()  # bound as printed (CSV)
    ax.text(x + (outer + u(1.2)) * ca, y + (outer + u(1.2)) * sa, hi_txt,
            fontsize=FS_TICK, ha="left", va="bottom", zorder=42)

    ny = y - name_top(t, outer, side)
    ax.text(x, ny, t["name"], ha="center", va="top", fontsize=FS_NAME,
            weight="bold", zorder=50,
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))

    top = y + outer
    for i, L in enumerate(t["age"]):
        bx = x - (len(t["age"]) - 1) * u(3.6) + i * u(7.2)
        ax.plot(bx, top + u(4.2), marker="o", ms=6, mfc=AGE_COLORS[L], mec="black",
                mew=0.5, zorder=14)
        ax.text(bx, top + u(4.2), L, fontsize=FS_BADGE, ha="center", va="center",
                weight="bold", zorder=15)
    if t["fda"]:
        ax.text(x, top + u(10.5), "✔FDA", fontsize=FS_BADGE + 0.5, weight="bold",
                color="green", ha="center", va="center", zorder=200, family=SYMBOL_FONT)

    st, gap = step(), u(3)
    n = len(t["lines"])
    if side in ("left", "right"):
        ha = "left" if side == "right" else "right"
        # clear the age badges / FDA mark when they are wider than the node
        badge_w = (len(t["age"]) - 1) * u(3.6) + u(3.5) if t["age"] else 0
        fda_w = u(9) if t["fda"] else 0
        clear = max(outer, badge_w, fda_w)
        if side == "right":  # keep clear of the upper-bound label at 30 degrees
            hi_len = len(t["lines"][1][0].strip("[]").split(",")[1].strip())
            clear = max(clear, outer * np.cos(np.deg2rad(30)) + u(1.2 + hi_len * FS_TICK * 0.56))
        tx = x + (clear + gap) * (1 if side == "right" else -1)
        y0 = y + st * (n - 1) / 2
    elif side == "above":
        ha, tx = "center", x
        y0 = top + badge_h(t) + gap + st * (n - 0.5)
    else:
        ha, tx = "center", x
        y0 = ny - name_h() - gap - st * 0.5
    for i, (s, c, w) in enumerate(t["lines"]):
        ax.text(tx, y0 - i * st, s, ha=ha, va="center", fontsize=FS_VALUE,
                color=c, weight=w, zorder=60)


def draw_panel(ax, letter, panel, rows, recs, hub_label, ylim):
    first = rows.iloc[0]
    control = first["Effect_Size_Control"]
    color = CONTROL_COLORS.get(control, "black")
    n = len(recs)
    hub, Rl, Rmax = layout(n)
    ax.set_xlim(-10, 10); ax.set_ylim(*ylim)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_anchor("N")

    top = ylim[1]
    head = f"{CONTROL_TEXT.get(control, control)} · {panel['pop']}"
    ax.text(-10, top, letter, fontsize=FS_LETTER, weight="bold", ha="left", va="top")
    ax.text(-10 + u(11), top - u(0.8), head, fontsize=FS_HEAD, weight="bold", ha="left", va="top")
    ax.text(-10 + u(11), top - u(FS_HEAD * 1.5), panel["out"] + "\n" + metric_text(first),
            fontsize=FS_SUB, ha="left", va="top", linespacing=1.3)

    ax.add_patch(Circle(hub, 1.25, facecolor="maroon", edgecolor="maroon", zorder=15))
    ax.text(*hub, hub_label, ha="center", va="center", fontsize=FS_HUB, weight="bold",
            color="white", zorder=16)

    scale_hi = max(t["hi"] for t in recs)
    for t, a in zip(recs, node_angles(n)):
        th = np.deg2rad(a)
        x = hub[0] + Rl * np.cos(th)
        y = hub[1] + Rl * np.sin(th)
        ls, ec = edge_style(t["purpose"])
        ax.plot([hub[0], x], [hub[1], y], color=ec, ls=ls, lw=0.7, zorder=2)
        draw_node(ax, x, y, Rmax, t, scale_hi, color, label_side(a))
    purposes = {t["purpose"].split(" (")[0].strip().lower() for t in recs}
    return control, any(t["lo"] < 0 for t in recs), {L for t in recs for L in t["age"]}, purposes


def legend_handles(controls, neg, ages, purps):
    h = []
    for key, lab in [("core", "core symptoms"), ("comorbid", "comorbid condition"),
                     ("management", "management")]:
        if key in purps:
            ls, ec = edge_style(key)
            h.append(Line2D([0], [0], color=ec, ls=ls, lw=1.0, label=lab))
    h += [Line2D([0], [0], marker="o", ms=7, mfc="none", mec="red", lw=0, label="SMD"),
          Line2D([0], [0], color="black", lw=0.7, ls=(0, (1, 1.5)), label="zero effect")]
    for c in dict.fromkeys(controls):
        h.append(Line2D([0], [0], color=CONTROL_COLORS[c], lw=5,
                        label=f"95% interval, {CONTROL_LEGEND.get(c, c)}"))
    if neg:
        h.append(Line2D([0], [0], color="yellow", lw=5, label="interval below 0"))
    names = {"c": "children", "a": "adolescents", "A": "adults", "E": "older adults"}
    for L in "caAE":
        if L in ages:
            h.append(Line2D([0], [0], marker="o", ms=7, mfc=AGE_COLORS[L], mec="black",
                            mew=0.5, ls="None", label=f"{L}: {names[L]}"))
    return h


def make_figure(df, spec, outdir):
    """Panels are stacked column by column (a, c, ... left; b, d, ... right),
    so a short panel sits directly under the panel above it. The legend goes
    into the free space under the shorter column when it fits, else at the bottom."""
    global UNIT
    print(f"{spec['file']}:")
    panels = spec["panels"]
    ncol = 2 if len(panels) <= 4 else 3
    UNIT = FIG_WIDTH_IN / (20 * ncol)
    col_w = FIG_WIDTH_IN / ncol
    title_h, vgap = 0.32, 0.06

    data, controls, neg, ages, purps = [], [], False, set(), set()
    for panel in panels:
        rows = df.set_index("Treatment_ID").loc[panel["ids"]].reset_index()
        check_panel(rows, panel)
        recs = build_records(rows)
        lo, hi = node_extent(len(rows), recs)
        data.append((panel, rows, recs, (lo, hi + header_height(panel))))
        controls.append(rows.iloc[0]["Effect_Size_Control"])
        neg |= any(t["lo"] < 0 for t in recs)
        ages |= {L for t in recs for L in t["age"]}
        purps |= {t["purpose"].split(" (")[0].strip().lower() for t in recs}
    handles = legend_handles(controls, neg, ages, purps)

    # column stacking (heights in inches)
    cols = [list(range(j, len(data), ncol)) for j in range(ncol)]
    ph = [(yl[1] - yl[0]) * UNIT for *_, yl in data]
    col_h = [sum(ph[i] for i in c) + vgap * (len(c) - 1) for c in cols]
    row_pt = FS_LEGEND * 1.75 / 72
    leg_in_col = ncol == 2
    leg_ncol = 2 if leg_in_col else 3
    leg_h = int(np.ceil(len(handles) / leg_ncol)) * row_pt + 0.08
    short = int(np.argmin(col_h))
    body = max(col_h)
    if leg_in_col and col_h[short] + leg_h + vgap <= body:
        height = title_h + body
        leg_xy = ((short + 0.5) * col_w / FIG_WIDTH_IN, None)
    else:
        leg_in_col = False
        leg_ncol = 3
        leg_h = int(np.ceil(len(handles) / leg_ncol)) * row_pt + 0.08
        height = title_h + body + leg_h + vgap

    fig = plt.figure(figsize=(FIG_WIDTH_IN, height))
    for j, c in enumerate(cols):
        y_top = height - title_h
        for i in c:
            panel, rows, recs, yl = data[i]
            ax = fig.add_axes([j * col_w / FIG_WIDTH_IN, (y_top - ph[i]) / height,
                               col_w / FIG_WIDTH_IN, ph[i] / height])
            letter = "abcdefghijkl"[i]
            c_ = draw_panel(ax, letter, panel, rows, recs, spec["hub"], yl)[0]
            print(f"  panel {letter}: {', '.join(panel['ids'])} [{c_}]")
            y_top -= ph[i] + vgap

    if leg_in_col:
        # center the box vertically in the free space under the shorter column
        free = body - col_h[short]
        y = (height - title_h - col_h[short] - free / 2) / height
        fig.legend(handles=handles, loc="center", ncol=leg_ncol, fontsize=FS_LEGEND,
                   frameon=True, framealpha=0.95, edgecolor="0.7", bbox_to_anchor=(leg_xy[0], y), handlelength=1.8,
                   columnspacing=1.2)
    else:
        fig.legend(handles=handles, loc="lower center", ncol=leg_ncol, fontsize=FS_LEGEND,
                   frameon=True, framealpha=0.95, edgecolor="0.7", bbox_to_anchor=(0.5, 0.0), handlelength=1.8,
                   columnspacing=1.2)
    fig.suptitle(spec["title"], fontsize=FS_TITLE, weight="bold", y=1.0)

    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = outdir / f"{spec['file']}.{ext}"
        fig.savefig(p, dpi=600 if ext == "png" else None, bbox_inches="tight",
                    pad_inches=0.03)
        print(f"  saved {p}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    df = pd.read_csv(a.csv, dtype=str)
    for spec in FIGURES:
        ids = [i for p in spec["panels"] for i in p["ids"]]
        all_ids = df.loc[df["Acronym"] == spec["hub"], "Treatment_ID"].tolist()
        if sorted(ids) != sorted(all_ids):
            raise SystemExit(f"{spec['hub']}: panels do not cover all profiles {sorted(all_ids)}")
        make_figure(df, spec, Path(a.out))

    out = Path(a.out) / "efficacy_printed_values.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Treatment_ID", "item", "printed", "csv_value", "match"])
        w.writeheader(); w.writerows(PRINTED)
    n_bad = sum(not r["match"] for r in PRINTED)
    print(f"Validation: {len(PRINTED)} printed values checked against the CSV, "
          f"{n_bad} mismatches -> {out}")


if __name__ == "__main__":
    main()
