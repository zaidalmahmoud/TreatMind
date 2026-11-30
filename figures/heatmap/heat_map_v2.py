"""
TreatMind V2 - Figure 4: heatmaps of disorders x treatments with Drugs.com
user ratings, grouped into four example categories (a-d), plus the treatment
(e) and disorder (f) abbreviation panels.

Adapted from the V1 script (heat_map.py) to the V2 long file:
  * reads data/TreatMind_long_V2.csv (one row per treatment profile);
  * rating = Users_Rating (Drugs.com snapshot read on Users_Rating_Access_Date);
  * a treatment name is reduced to its base name by dropping any parenthesis
    (e.g. "Cognitive Behavioral Therapy (Adjunct)" -> "Cognitive Behavioral
    Therapy"), as in V1, so one row = one treatment;
  * drawn at final print size (landscape page) in Arial.

Validation (written to output/heatmap_validation.txt; the script stops on a
mismatch): every profile is drawn in exactly one cell; every rated profile is
shown with its CSV rating; every abbreviation maps to one treatment.

Run from the TreatMind_Code folder:
    python figures/heatmap/heat_map_v2.py
"""
import argparse
import logging
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, Rectangle
from matplotlib.collections import PatchCollection

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["font.family"] = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DEFAULT_CSV = ROOT / "data" / "TreatMind_long_V2.csv"
DEFAULT_OUT = HERE / "output"

# ---- final print size (landscape page) and printed font sizes (pt) ----------
FIGSIZE = (9.7, 6.9)
FS_PANEL_TITLE = 7.5
FS_LETTER = 9
FS_AXLABEL = 6.5
FS_TICK = 4.3
FS_MAP = 4.3
FS_LEGEND = 6
FS_CBAR = 6

GRAY_NOT_INCLUDED = "#d0d0d0"
PALE_LEMON_INCLUDED = "#FFF7B2"   # included but no rating
cmap_cont = mpl.colors.LinearSegmentedColormap.from_list("lemon_turq", ["#598883", "#00FFEA"])

# ---------------------------------------------------------------------------
# Names (V1 rules)
# ---------------------------------------------------------------------------
# Naming variants of the same treatment, counted once (one heatmap row).
# Kept separate on purpose (different technique or target): TMS vs rTMS,
# Virtual Reality Therapy vs VR Exposure Therapy, Parent Training vs
# Behavioral Parent Training, Exercise vs Physical Activity, Family Therapy vs
# Multidimensional Family Therapy, Group Therapy vs Group CBT.
SAME_TREATMENT = {
    "Individual Cognitive Behavioral Therapy": "Cognitive Behavioral Therapy",
    "Exercise Interventions": "Exercise",
    "Mindfulness-Based Interventions": "Mindfulness",
    "Guanfacine Extended-Release": "Guanfacine",
}


def base_name(name):
    """Drop any parenthesis (V1 rule), then merge naming variants: one row per treatment."""
    b = re.sub(r"\s*\(.*?\)", "", str(name)).strip()
    return SAME_TREATMENT.get(b, b)


# V1 abbreviations (reproduced by running the V1 heat_map.py on the V1 data),
# kept so that treatments present in V1 keep their V1 abbreviation.
V1_SHORT = {
    "Acamprosate": "ACA",
    "Acceptance and Commitment Therapy": "ACT",
    "Adderall": "ADD",
    "Alprazolam": "ALP",
    "Amineptine": "AMIN",
    "Amitriptyline": "AMI",
    "Aripiprazole": "ARI",
    "Art": "ART",
    "Atomoxetine": "ATO",
    "Azstarys": "AZS",
    "Baclofen": "BAC",
    "Behavior-based Educational Programming": "BEP",
    "Behavioral Couples Therapy and Cognitive Behavioral Therapy": "BCT+CBT",
    "Behavioral Parent Training": "BPT",
    "Behavioral Support": "BS",
    "Behavioral Therapy": "BT",
    "Buprenorphine": "BUPR",
    "Bupropion": "BUP",
    "Buspirone": "BUS",
    "Cannabidiol": "CAN",
    "Carbamazepine": "CAR",
    "Case Management": "CAM",
    "Citalopram": "CIT",
    "Clomipramine": "CLO",
    "Clonazepam": "CLON",
    "Clonidine": "CLONI",
    "Clozapine": "CLOZ",
    "Cognitive Analytic Therapy": "CAT",
    "Cognitive Behavioral Therapy": "CBT",
    "Cognitive Behavioral Therapy and Gradual Tapering": "CBT+GRT",
    "Cognitive Behavioral Therapy for Insomnia and Gradual Tapering": "CBTI+GRT",
    "Cognitive Behavioral Therapy/Education": "CBTE",
    "Cognitive Processing Therapy": "CPT",
    "Cognitive Therapy": "CT",
    "Computer-based self-help programs": "CSP",
    "Contingency Management": "CM",
    "Contingency Management and Cognitive Behavioral Therapy": "CM+CBT",
    "Contingency Management and Community Reinforcement Approach": "CM+CRA",
    "Craving Behavioral Intervention": "CBI",
    "D-cycloserine and Exposure Therapy": "DCYC+ET",
    "Dextroamphetamine": "DEX",
    "Dialectical Behavior Therapy": "DBT",
    "Diazepam": "DIA",
    "Disulfiram": "DIS",
    "Divalproex Sodium": "DS",
    "Duloxetine": "DUL",
    "Ecotherapy": "ECO",
    "Electroconvulsive Therapy": "ECT",
    "Emotion-focused coping": "EC",
    "Enhanced Cognitive Behavioral Therapy": "ECBT",
    "Equine-Assisted Activities": "EA",
    "Escitalopram": "ESC",
    "Exercise": "EXE",
    "Exposure Therapy": "ET",
    "Exposure Therapy and Cognitive Therapy": "ET+CT",
    "Eye Movement Desensitization and Reprocessing": "EMDR",
    "FAAH Inhibitor PF-04457845": "FAAHI",
    "Family Therapy": "FT",
    "Family-based prevention programs": "FPP",
    "Flumazenil": "FLUM",
    "Fluoxetine": "FLU",
    "Fluvoxamine": "FLUV",
    "Gabapentin": "GAB",
    "Glucocorticoids and Exposure Therapy": "GLU+ET",
    "Grief-Focused Cognitive Behavioral Therapy": "GFCBT",
    "Group Cognitive Behavioral Therapy": "GCBT",
    "Group Therapy": "GT",
    "Guanfacine": "GUA",
    "Guided Self-help Cognitive Behavioral Therapy-Enhanced": "GSCBT",
    "Haloperidol": "HAL",
    "Hypnotherapy": "HYP",
    "IN Esketamine": "INE",
    "IV Ketamine": "IVK",
    "Imipramine": "IMI",
    "Interpersonal Therapy": "IT",
    "Lamotrigine": "LAM",
    "Lisdexamfetamine": "LIS",
    "Lithium": "LIT",
    "Lofexidine": "LOF",
    "Lorazepam": "LOR",
    "Lurasidone": "LUR",
    "Matrix Model": "MM",
    "Mazindol": "MAZ",
    "Meaning-Focused Coping": "MC",
    "Meditation": "MED",
    "Melatonin": "MEL",
    "Memantine": "MEM",
    "Mentalization-Based Treatment": "MT",
    "Methadone": "MET",
    "Methylene Blue and Exposure Therapy": "METHB+ET",
    "Methylphenidate": "METH",
    "Midazolam": "MID",
    "Mindfulness": "MIN",
    "Mirtazapine": "MIR",
    "Modafinil": "MOD",
    "Mode Deactivation Therapy": "MDT",
    "Motivational Interviewing": "MI",
    "N-Acetylcysteine": "NAC",
    "Nabilone": "NAB",
    "Nabiximols": "NABI",
    "Naltrexone": "NAL",
    "Naltrexone and Bupropion": "N+B",
    "Nicotine Gum": "NG",
    "Nicotine Patches": "NP",
    "Olanzapine": "OLA",
    "Olanzapine and Fluoxetine": "O+F",
    "One-Session Exposure-Based CBT": "OSECBT",
    "Oxazepam": "OXA",
    "Oxytocin": "OXY",
    "Paliperidone": "PAL",
    "Paroxetine": "PAR",
    "Phase-Based Trauma-Focused Therapy": "PTT",
    "Phenelzine": "PHE",
    "Physical Activity": "PA",
    "Prazosin": "PRA",
    "Pregabalin": "PRE",
    "Problem-focused coping": "PC",
    "Propranolol and Exposure Therapy": "PROP+ET",
    "Psychodynamic Therapy": "PT",
    "Psychoeducation": "PSY",
    "Quetiapine": "QUE",
    "Relaxation Training": "RT",
    "Repetitive Transcranial Magnetic Stimulation": "RTMS",
    "Risperidone": "RIS",
    "Schema Therapy": "SCT",
    "Sertraline": "SER",
    "Social Skills Training": "SST",
    "Solution-Focused Therapy": "SFT",
    "Supportive Therapy": "ST",
    "Third Wave Cognitive Behavioral Therapy": "TWCBT",
    "Thyroid Hormone": "TH",
    "Topiramate": "TOP",
    "Tramadol": "TRA",
    "Transcranial Direct Current Stimulation": "TDCS",
    "Transference-Focused Psychotherapy": "TP",
    "Trauma-focused Cognitive Behavioral Therapy": "TCBT",
    "Varenicline": "VAR",
    "Venlafaxine": "VEN",
    "Virtual Reality Exposure Therapy": "VRET",
    "Virtual Reality Therapy": "VRT",
}

# abbreviations for names new in V2 (and V1 special cases)
FIXED_SHORT = {
    "Olanzapine and Fluoxetine": "O+F",
    "Acceptance and Commitment Therapy": "ACT",
    "Behavioral Couples Therapy and Cognitive Behavioral Therapy": "BCT+CBT",
    "Eye Movement Desensitization and Reprocessing": "EMDR",
    "Exposure Therapy and Cognitive Therapy": "ET+CT",
    "Cognitive Behavioral Therapy and Gradual Tapering": "CBT+GRT",
    "Cognitive Behavioral Therapy for Insomnia and Gradual Tapering": "CBTI+GRT",
    "Contingency Management and Cognitive Behavioral Therapy": "CM+CBT",
    "Contingency Management and Community Reinforcement Approach": "CM+CRA",
    "D-cycloserine and Exposure Therapy": "DCYC+ET",
    "Glucocorticoids and Exposure Therapy": "GLU+ET",
    "Methylene Blue and Exposure Therapy": "METHB+ET",
    "Naltrexone and Bupropion": "N+B",
    "Propranolol and Exposure Therapy": "PROP+ET",
    "Electroconvulsive Therapy": "ECT",
    "Cognitive Behavioral Therapy/Education": "CBTE",
    "Group Cognitive Behavioral Therapy": "GCBT",
    "Grief-Focused Cognitive Behavioral Therapy": "GFCBT",
    "Supportive Therapy": "ST",
    "Schema Therapy": "SCT",
    "One-Session Exposure-Based CBT": "OSECBT",
    "N-Acetylcysteine": "NAC",
    "FAAH Inhibitor PF-04457845": "FAAHI",
    "IN Esketamine": "INE",
    "IV Ketamine": "IVK",
    "Solution-Focused Therapy": "SFT",
    # new in V2
    "Individual Cognitive Behavioral Therapy": "INDCBT",
    "Internet-Delivered Cognitive Behavioral Therapy with Therapist Support": "INTCBT",
    "Parent Training": "PTR",
    "Guided Self-help Cognitive Behavioral Therapy": "GSHCBT",
    "Enhanced Cognitive Behavioral Therapy": "ECBT",
    "Third Wave Cognitive Behavioral Therapy": "TWCBT",
    "Trauma-focused Cognitive Behavioral Therapy": "TFCBT",
    "Xanomeline-Trospium": "XAN-TRO",
    "Guanfacine Extended-Release": "GUA-ER",
    "Viloxazine Extended-Release": "VIL-ER",
    "Gradual Dose Reduction": "GDR",
    "Prolonged Grief Disorder Therapy": "PGDT",
    "Repetitive Transcranial Magnetic Stimulation": "RTMS",
    "Transcranial Magnetic Stimulation": "TMS",
    "Transcranial Direct Current Stimulation": "TDCS",
    "Slow-Release Oral Morphine": "SROM",
    "Heroin-Assisted Treatment": "HAT",
    "Multidimensional Family Therapy": "MDFT",
    "Naturalistic Developmental Behavioral Interventions": "NDBI",
    "Mindfulness-Based Interventions": "MBI",
    "Exercise Interventions": "EXI",
    "Prescription Psychostimulants": "PPS",
    "Virtual Reality Exposure Therapy": "VRET",
    "Virtual Reality Therapy": "VRT",
}


def auto_short(s):
    parts = re.split(r"\s+", s)
    if len(parts) > 1:
        return "".join(p[0].upper() for p in parts if p and p.lower() != "and")
    return parts[0][:3].upper()


def make_shortcuts(names):
    """Unique abbreviation per treatment (fixed list first, then V1-style)."""
    out, used = {}, {}
    names = sorted(names, key=lambda n: (n not in V1_SHORT, names.index(n)))
    for tf in names:
        sc = V1_SHORT.get(tf) or FIXED_SHORT.get(tf) or auto_short(tf)
        i = 3
        while sc in used and used[sc] != tf:          # resolve clashes
            if " " not in tf and i < len(tf):
                sc = sc + tf[i].upper(); i += 1
            else:
                sc = sc + str(sum(1 for k in used if k.startswith(sc)) + 1)
        used[sc] = tf
        out[tf] = sc
    return out


# ---------------------------------------------------------------------------
# Categories (V1 example grouping; drug sets extended for V2 names)
# ---------------------------------------------------------------------------
SSRI = {"fluoxetine", "sertraline", "escitalopram", "citalopram", "paroxetine", "fluvoxamine"}
SNRI = {"venlafaxine", "duloxetine", "desvenlafaxine"}
TCA = {"amitriptyline", "imipramine", "clomipramine", "nortriptyline"}
MAOI = {"phenelzine", "tranylcypromine", "moclobemide"}
ANTIPSY = {"risperidone", "olanzapine", "quetiapine", "aripiprazole", "haloperidol", "clozapine",
           "ziprasidone", "lurasidone", "cariprazine", "paliperidone", "chlorpromazine",
           "brexpiprazole", "xanomeline"}
THERAPY_KEYWORDS = {"therapy", "psychotherapy", "cbt", "dbt", "emdr", "exposure", "schema",
                    "parent", "interpersonal", "mentalization", "cognitive", "behavioral",
                    "acceptance", "motivation", "family", "group"}


def classify(t, type_raw):
    name = t.lower()
    if t in ("Family-based prevention programs", "Psychoeducation", "Art") or "Electro" in t:
        return "other"
    if t in ("Mindfulness", "Meditation", "Mindfulness-Based Interventions"):
        return "therapy"
    if "magnetic stimulation" in name or "current stimulation" in name:
        return "other"
    if any(k in (type_raw or "").lower() for k in ["therapy", "psychotherapy"]) or \
            any(k in name for k in THERAPY_KEYWORDS):
        return "therapy"
    if any(k in name for k in (SSRI | SNRI | TCA | MAOI)):
        return "antidepressant"
    if "mirtazapine" in name or ("bupropion" in name and "naltrexone" not in name):
        return "antidepressant"
    if any(k in name for k in ANTIPSY):
        return "antipsychotic"
    return "other"


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = []

    df = pd.read_csv(a.csv, dtype=str)
    df["Base"] = df["Treatment"].map(base_name)
    df["Rating"] = pd.to_numeric(df["Users_Rating"], errors="coerce")
    df["Category"] = [classify(b, t) for b, t in zip(df["Base"], df["Type"].fillna(""))]

    disorders = list(dict.fromkeys(df["Acronym"]))
    full = dict(zip(df["Acronym"], df["Disorder"]))
    cats = ["antidepressant", "antipsychotic", "therapy", "other"]
    titles = ["Antidepressants", "Antipsychotics", "Psychological therapies", "Other treatments"]

    shortcuts = make_shortcuts(list(dict.fromkeys(
        b for c in cats for b in df.loc[df["Category"] == c, "Base"])))
    if len(set(shortcuts.values())) != len(shortcuts):
        raise SystemExit("abbreviations are not unique")

    matrices = {}
    for c in cats:
        sub = df[df["Category"] == c]
        names = list(dict.fromkeys(sub["Base"]))
        mat = pd.DataFrame(np.nan, index=[shortcuts[n] for n in names], columns=disorders)
        for _, r in sub.iterrows():
            sc, acr = shortcuts[r["Base"]], r["Acronym"]
            cur = mat.loc[sc, acr]
            val = -1.0 if pd.isna(r["Rating"]) else float(r["Rating"])
            if not pd.isna(cur) and cur >= 0 and val >= 0 and cur != val:
                raise SystemExit(f"{acr} {r['Base']}: two different ratings in one cell")
            mat.loc[sc, acr] = val if pd.isna(cur) else max(cur, val)
        matrices[c] = mat

    # ---------------- validation ----------------
    for _, r in df.iterrows():
        v = matrices[r["Category"]].loc[shortcuts[r["Base"]], r["Acronym"]]
        if pd.isna(v):
            raise SystemExit(f"{r['Treatment_ID']} not drawn")
        if not pd.isna(r["Rating"]) and v != r["Rating"]:
            raise SystemExit(f"{r['Treatment_ID']}: cell {v} != CSV rating {r['Rating']}")
    n_cells = sum(int(m.notna().values.sum()) for m in matrices.values())
    n_rated_cells = sum(int((m.values >= 0).sum()) for m in matrices.values())
    merged = df.groupby(["Acronym", "Base"]).size()
    log += [
        f"profiles: {len(df)}",
        f"filled cells: {n_cells} (profiles sharing a base name within a disorder share one cell: "
        f"{int((merged > 1).sum())} cells, " + ", ".join(f"{k[0]}:{k[1]}" for k in merged[merged > 1].index) + ")",
        f"rated profiles: {int(df['Rating'].notna().sum())}; rated cells: {n_rated_cells}",
        f"rating range: {df['Rating'].min()} - {df['Rating'].max()}",
        f"rows (distinct treatments after dropping parentheses): {len(shortcuts)}",
        "rows per category: " + ", ".join(f"{t}: {matrices[c].shape[0]}" for c, t in zip(cats, titles)),
        "access date(s): " + ", ".join(sorted(df["Users_Rating_Access_Date"].dropna().unique())),
        "", "Category assignment:",
    ] + [f"  {c}: " + "; ".join(sorted(df.loc[df['Category'] == c, 'Base'].unique())) for c in cats]
    (out / "heatmap_validation.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log[:7]))

    # ---------------- plot ----------------
    # Heatmaps on the left two thirds (full height, equal row height in every
    # panel); panels f (treatments) and e (disorders) stacked on the right.
    fig = plt.figure(figsize=FIGSIZE)
    nrows = [matrices[c].shape[0] for c in cats]
    gs = gridspec.GridSpec(2, 2, height_ratios=[max(nrows[:2]) + 7, max(nrows[2:]) + 7],
                           left=0.045, right=0.635, top=0.905, bottom=0.075,
                           wspace=0.24, hspace=0.24)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

    vals = df["Rating"].dropna()
    norm = mpl.colors.Normalize(vmin=vals.min(), vmax=vals.max())

    for ax, c, title, letter in zip(axes, cats, titles, "abcd"):
        mat = matrices[c]
        n_r, n_c = mat.shape
        # one vector rectangle per cell (color and white border are one shape,
        # so they stay aligned at any zoom; a bitmap would be resampled)
        rects, colors = [], []
        for i in range(n_r):
            for j in range(n_c):
                v = mat.iat[i, j]
                if pd.isna(v):
                    col = GRAY_NOT_INCLUDED
                elif v < 0:
                    col = PALE_LEMON_INCLUDED
                else:
                    col = cmap_cont(norm(v))
                rects.append(Rectangle((j - 0.5, i - 0.5), 1, 1))
                colors.append(col)
        ax.add_collection(PatchCollection(rects, facecolors=colors, edgecolors="white",
                                          linewidths=0.4))
        ax.set_xlim(-0.5, n_c - 0.5); ax.set_ylim(n_r - 0.5, -0.5)
        ax.set_xticks(np.arange(n_c)); ax.set_yticks(np.arange(n_r))
        ax.set_xticklabels(mat.columns, rotation=90, fontsize=FS_TICK, fontweight="bold")
        ax.set_yticklabels(mat.index, fontsize=FS_TICK, fontweight="bold")
        ax.tick_params(length=1.5, width=0.4, pad=1)
        ax.grid(False)
        for sp in ax.spines.values(): sp.set_linewidth(0.5)
        ax.set_title(title, fontsize=FS_PANEL_TITLE, fontweight="bold", pad=3)
        ax.set_xlabel("Disorder", fontsize=FS_AXLABEL, labelpad=1)
        ax.set_ylabel("Treatment", fontsize=FS_AXLABEL, labelpad=1)
        ax.text(-0.13, 1.02, letter, transform=ax.transAxes, fontsize=FS_LETTER,
                fontweight="bold", va="bottom")

    # legend and color bar (top row)
    leg = fig.legend(handles=[
        Patch(facecolor=GRAY_NOT_INCLUDED, edgecolor="k", lw=0.4, label="Not in the dataset for this disorder"),
        Patch(facecolor=PALE_LEMON_INCLUDED, edgecolor="k", lw=0.4, label="In the dataset, no user rating"),
        Patch(facecolor=cmap_cont(0.95), edgecolor="k", lw=0.4, label="In the dataset and user-rated (intensity = rating)")],
        loc="upper left", bbox_to_anchor=(0.005, 0.998), ncol=3, frameon=False,
        fontsize=FS_LEGEND, handlelength=1.4, columnspacing=1.5)
    W, H = FIGSIZE
    cax = fig.add_axes([0.60, 0.978, 0.13, 0.012])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap_cont, norm=norm, orientation="horizontal")
    cax.text(1.04, 0.5, "User rating on Drugs.com", transform=cax.transAxes,
             fontsize=FS_CBAR, va="center", ha="left")
    cax.tick_params(labelsize=FS_CBAR, width=0.4, length=2, pad=1)
    cb.outline.set_linewidth(0.4)

    # e (treatments) and f (disorders), right column, bold as in V1.
    # Every line is placed on its own and the line step is chosen so that e and
    # f fill the column from the top down to the bottom of the heatmaps; widths
    # are measured, not estimated. The result is the same whatever the system
    # font metrics are.
    short_full = {v: k for k, v in shortcuts.items()}

    def shorten(n):
        return (n.replace(" Cognitive Behavioral Therapy", " CBT")
                 .replace("Cognitive Behavioral Therapy for", "CBT for")
                 .replace("Cognitive Behavioral Therapy and", "CBT and")
                 .replace("Contingency Management and Community", "CM and Community")
                 .replace("Internet-Delivered CBT with Therapist Support", "Internet CBT, therapist-supported")
                 .replace("Naturalistic Developmental Behavioral Interventions", "Naturalistic Dev. Behavioral Interv."))
    lines = [f"{sc}: {shorten(short_full[sc])}" for sc in sorted(short_full, key=lambda s: s.lower())]
    half = (len(lines) + 1) // 2
    col1, col2 = lines[:half], lines[half:]

    renderer = fig.canvas.get_renderer()

    def width_in(txt, fs=FS_MAP):
        t = fig.text(0, 0, txt, fontsize=fs, fontweight="bold")
        w = t.get_window_extent(renderer).width / fig.dpi
        t.remove()
        return w

    x0 = 0.655                       # left edge of the column (figure fraction)
    x_text = x0 + 0.004
    col_w_in = (1.0 - x_text) * W - 0.03
    w1 = max(width_in(l) for l in col1)
    x2 = x_text + (w1 + 0.12) / W
    w2 = max(width_in(l) for l in col2)
    if x2 * W + w2 > W:
        print(f"warning: panel e runs {x2 * W + w2 - W:.2f} in past the right edge")

    # wrap the disorder list by measured width
    words = (" | ".join(f"{acr}: {full[acr]}" for acr in disorders)).split(" ")
    dis_lines, cur = [], ""
    for wd in words:
        trial = (cur + " " + wd).strip()
        if width_in(trial) <= col_w_in or not cur:
            cur = trial
        else:
            dis_lines.append(cur); cur = wd
    dis_lines.append(cur)

    # vertical budget (inches): headers + gaps + lines; solve for the line step
    top_in = 0.935 * H
    bottom_in = 0.015 * H            # bottom of the figure (level with the x-axis labels)
    head_in = (FS_MAP + 1.5) * 1.6 / 72
    gap_in = 0.16
    n_lines = len(col1) + len(dis_lines)
    step_in = (top_in - bottom_in - 2 * head_in - gap_in) / n_lines
    print(f"panel e/f: {len(col1)} + {len(dis_lines)} lines, step {step_in * 72:.2f} pt")
    step_in = min(max(step_in, FS_MAP * 1.15 / 72), FS_MAP * 1.8 / 72)

    def put_header(letter, title, y_in):
        fig.text(x0 - 0.012, y_in / H, letter, fontsize=FS_LETTER, fontweight="bold", va="bottom")
        fig.text(x_text, y_in / H + 0.002, title, fontsize=FS_MAP + 1.5, fontweight="bold", va="bottom")

    y = top_in
    put_header("e", "Treatments (abbreviation: full name)", y)
    y -= head_in
    for i in range(len(col1)):
        yy = (y - i * step_in) / H
        fig.text(x_text, yy, col1[i], fontsize=FS_MAP, fontweight="bold", va="center")
        if i < len(col2):
            fig.text(x2, yy, col2[i], fontsize=FS_MAP, fontweight="bold", va="center")
    y -= len(col1) * step_in + gap_in
    put_header("f", "Disorders (abbreviation: full name)", y)
    y -= head_in
    for i, l in enumerate(dis_lines):
        fig.text(x_text, (y - i * step_in) / H, l, fontsize=FS_MAP, fontweight="bold", va="center")
    if y - (len(dis_lines) - 1) * step_in < bottom_in - 0.01:
        print("warning: panel f runs below the figure")

    for ext in ("pdf", "png"):
        p = out / f"Fig4_heatmap.{ext}"
        fig.savefig(p, dpi=600 if ext == "png" else None, bbox_inches="tight", pad_inches=0.03)
        print("saved", p)
    plt.close(fig)


if __name__ == "__main__":
    main()
