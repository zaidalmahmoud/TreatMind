import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import re
import os
from matplotlib.patches import Patch
import textwrap

# ---------------- CONFIG ----------------
CSV_PATH = "treatments.csv"
OUT_DIR = "figures_heatmaps"
os.makedirs(OUT_DIR, exist_ok=True)

FIGSIZE = (28, 22)
DPI = 300

# Font sizes
FONT_TITLE = 18
FONT_AXLABEL = 14
FONT_TICKS = 14
FONT_MAP = 10   # mapping column
FONT_DISORDER_MAP = 10  # horizontal below panels

# Colors
# GRAY_NOT_INCLUDED = "#d0d0d0"
# PALE_LEMON_INCLUDED =  "#FFFACD"  # included but no rating "#FFFACD" "#FFF5B1"
# cmap_cont = mpl.colors.LinearSegmentedColormap.from_list("lemon_turq", ["#A8E6A3", "#40E0D0"])

GRAY_NOT_INCLUDED = "#d0d0d0"
PALE_LEMON_INCLUDED = "#FFF7B2" # included but no rating
cmap_cont = mpl.colors.LinearSegmentedColormap.from_list("lemon_turq", ["#598883", "#00FFEA"])

# ---------------- HELPERS ----------------
def clean_raw(name: str):
    if not isinstance(name, str):
        return None
    s = name.strip()
    low = s.lower()
    has_and = " and " in low
    has_paren = "(" in s or ")" in s
    if has_paren and ("olanzapine" not in low and "fluoxetine" not in low):
         return s[:s.index("(")-1]
    # if has_and and s!="Acceptance and Commitment Therapy" and ("olanzapine" not in low and "fluoxetine" not in low):
    #     return None
    return s

def treatment_shortcut(name: str):
    s = str(name).strip()
    low = s.lower()
    if "olanzapine" in low and "fluoxetine" in low:
        return "O+F"
    if low=="acceptance and commitment therapy":
        return "ACT"
    if s=="Behavioral Couples Therapy and Cognitive Behavioral Therapy":
        return "BCT+CBT"
    if s=="Eye Movement Desensitization and Reprocessing":
        return "EMDR"
    if s=="Exposure Therapy and Cognitive Therapy":
        return "ET+CT"
    if s=="Cognitive Behavioral Therapy and Gradual Tapering":
        return "CBT+GRT"
    if s =="Cognitive Behavioral Therapy for Insomnia and Gradual Tapering":
        return "CBTI+GRT"
    if s == "Contingency Management and Cognitive Behavioral Therapy":
        return "CM+CBT"
    if s == "Contingency Management and Community Reinforcement Approach":
        return "CM+CRA"
    if s == "D-cycloserine and Exposure Therapy":
        return "DCYC+ET"
    if s == "Glucocorticoids and Exposure Therapy":
        return "GLU+ET"
    if s == "Methylene Blue and Exposure Therapy":
        return "METHB+ET"
    if s == "Naltrexone and Bupropion":
        return "N+B"
    if s == "Propranolol and Exposure Therapy":
        return "PROP+ET"

    parts = re.split(r'\s+', s)
    if "and" in [p.lower() for p in parts]:
        tokens = []
        for p in parts:
            if p.lower() == "and":
                tokens.append("+")
            else:
                tokens.append(p)
        sc = []
        for t in tokens:
            if t == "+":
                sc.append("+")
            else:
                sc.append(t[0].upper())
        return "".join(sc)
    if len(parts) > 1:
        return "".join([p[0].upper() for p in parts if p.strip() != ""])
    return parts[0][:3].upper()

def parse_rating(val):
    try:
        if pd.isna(val):
            return None
        v = float(str(val).strip())
        if v < 0:
            return None
        return v
    except:
        return None

# ---------------- READ CSV ----------------
df = pd.read_csv(CSV_PATH, dtype=str)
if "Disorder" not in df.columns or "Acronym" not in df.columns:
    raise ValueError("CSV must contain 'Disorder' and 'Acronym' columns.")

rows = []
for idx, row in df.iterrows():
    disorder_full = row["Disorder"]
    disorder_acr = row["Acronym"] if not pd.isna(row["Acronym"]) else disorder_full
    for i in range(1, 11):
        tcol = f"Treatment_{i}"
        rcol = f"Users_Rating_{i}"
        typecol = f"Type_{i}"
        if tcol not in row or pd.isna(row[tcol]):
            continue
        raw_t = str(row[tcol]).strip()
        cleaned = clean_raw(raw_t)
        if cleaned is None:
            continue
        rating = parse_rating(row[rcol]) if rcol in row else None
        ttype = row[typecol] if typecol in row and not pd.isna(row[typecol]) else ""
        rows.append({
            "Disorder_full": disorder_full,
            "Disorder_acr": disorder_acr,
            "Treatment_full": cleaned,
            "Rating": rating,
            "Type_raw": ttype
        })

long = pd.DataFrame(rows)
if long.empty:
    raise ValueError("No treatments survived cleaning rules. Check CSV or cleaning rules.")

# ---------------- CLASSIFICATION ----------------
SSRI = {"fluoxetine","sertraline","escitalopram","citalopram","paroxetine","fluvoxamine"}
SNRI = {"venlafaxine","duloxetine","desvenlafaxine"}
TCA  = {"amitriptyline","imipramine","clomipramine","nortriptyline"}
MAOI = {"phenelzine","tranylcypromine","moclobemide"}
ANTIPSY = {"risperidone","olanzapine","quetiapine","aripiprazole","haloperidol","clozapine",
           "ziprasidone","lurasidone","cariprazine","paliperidone","chlorpromazine"}
THERAPY_KEYWORDS = {"therapy","psychotherapy","cbt","dbt","emdr","exposure","schema","parent",
                    "interpersonal","mentalization","cognitive","behavioral","acceptance",
                    "motivation","family","group"}

def classify(t, type_raw):
    name = t.lower()

    #exceptions:
    if t=="Family-based prevention programs" or t == "Psychoeducation" or t =="Art" or "Electro" in t:
        return "other"
    elif t=="Mindfulness" or t == "Meditation":
        return "therapy"


    if any(k in (type_raw or "").lower() for k in ["therapy","psychotherapy"]) or \
       any(k in name for k in THERAPY_KEYWORDS):
        return "therapy"
    if any(k in name for k in (SSRI | SNRI | TCA | MAOI)):
        return "antidepressant"
    if "mirtazapine" in name or ("bupropion" in name and "naltrexone" not in name):
        return "antidepressant"
    if any(k in name for k in ANTIPSY):
        return "antipsychotic"
    return "other"

long["Category"] = long.apply(lambda r: classify(r["Treatment_full"], r["Type_raw"]), axis=1)

# ---------------- PREPARE MATRICES ----------------
cats = ["antidepressant","antipsychotic","therapy","other"]
matrices = {}
mapping_short_to_full = {}
disorders_acr = list(dict.fromkeys(long["Disorder_acr"].tolist()))
disorders_full_map = {row["Disorder_acr"]: row["Disorder_full"] for _, row in long.drop_duplicates(subset=["Disorder_acr"]).iterrows()}

for cat in cats:
    subset = long[long["Category"]==cat]
    t_full_list = list(dict.fromkeys(subset["Treatment_full"].tolist()))
    if len(t_full_list) == 0:
        matrices[cat] = pd.DataFrame(index=[], columns=disorders_acr)
        continue
    short_names=[]
    for tf in t_full_list:
        sc = treatment_shortcut(tf)
        base = sc
        i=3

        #exception list:
        if tf == "Electroconvulsive Therapy":
            sc="ECT"
        elif tf.endswith("/Education"):
            sc="CBTE"
        elif tf == "Group Cognitive Behavioral Therapy":
            sc="GCBT"
        elif tf == "Grief-Focused Cognitive Behavioral Therapy":
            sc="GFCBT"
        elif tf == "Supportive Therapy":
            sc="ST"
        elif tf == "Schema Therapy":
            sc="SCT"
        elif "One-Session Exposure-Based" in tf:
            sc="OSECBT"
        elif "N-Acetylcysteine" in tf:
            sc="NAC"
        elif "FAAH Inhibitor" in tf:
            sc="FAAHI"
        elif "IN Esketamine" in tf:
            sc="INE"
        elif "IV Ketamine" in tf:
            sc= "IVK"
        elif "Solution" in tf:
            sc="SFT"

        elif " " not in tf.strip():
            while sc in mapping_short_to_full and mapping_short_to_full[sc] != tf:
                sc+=tf[i].upper() #f"{base}{i}"
                i+=1
        elif sc in mapping_short_to_full and mapping_short_to_full[sc] != tf: # has space multiword treatment
            if "-" in tf and tf.index("-")< tf.index(" "):
                sc=sc[0]+ tf[tf.index("-")+1].upper()+sc[1:]
            else:
                sc=sc[0]+tf[1].upper()+sc[1:]
        short_names.append(sc)
        mapping_short_to_full[sc]=tf
    mat = pd.DataFrame(index=short_names, columns=disorders_acr, dtype=float)
    mat.loc[:,:]=np.nan
    for tf, sc in zip(t_full_list, short_names):
        rows_tf = subset[subset["Treatment_full"]==tf]
        for _, r in rows_tf.iterrows():
            acr = r["Disorder_acr"]
            rating = r["Rating"]
            mat.loc[sc, acr] = -1.0 if pd.isna(rating) else rating
    matrices[cat] = mat

# ---------------- PLOT ----------------
import matplotlib.gridspec as gridspec
fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
gs = gridspec.GridSpec(2, 3, width_ratios=[1,1,0.45], height_ratios=[1,3.5], wspace=0.4, hspace=0.25)

axes = [fig.add_subplot(gs[0,0]), fig.add_subplot(gs[0,1]),
        fig.add_subplot(gs[1,0]), fig.add_subplot(gs[1,1])]
panel_titles = ["A — Antidepressants","B — Antipsychotics","C — Psychological therapies","D — Other treatments"]

all_ratings = [v for cat in cats for v in matrices[cat].values.flatten() if not pd.isna(v) and v>=0]
vmin, vmax = (0,10) if not all_ratings else (min(all_ratings), max(all_ratings))
if vmin==vmax: vmin, vmax=0, max(10,vmax)
norm = mpl.colors.Normalize(vmin=vmin,vmax=vmax)
sm = mpl.cm.ScalarMappable(cmap=cmap_cont,norm=norm)
sm.set_array([])

for ax, cat, title in zip(axes,cats,panel_titles):
    mat = matrices[cat]
    if mat.shape[0]==0:
        ax.text(0.5,0.5,"No treatments\nin this category",ha="center",va="center",fontsize=FONT_TITLE)
        ax.set_axis_off()
        ax.set_title(title,fontsize=FONT_TITLE,fontweight="bold")
        continue
    n_rows,n_cols = mat.shape
    img=np.zeros((n_rows,n_cols,3))
    img[:,:,:]=mpl.colors.to_rgb(GRAY_NOT_INCLUDED)
    for i,row_label in enumerate(mat.index):
        for j,col_label in enumerate(mat.columns):
            val=mat.iloc[i,j]
            if pd.isna(val): continue
            if val==-1.0: img[i,j,:]=mpl.colors.to_rgb(PALE_LEMON_INCLUDED)
            else: img[i,j,:]=cmap_cont(norm(float(val)))[:3]
    ax.imshow(img,aspect='auto',interpolation='nearest',origin='upper')
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(mat.columns, rotation=90, ha='center', fontsize=FONT_TICKS, fontweight='bold')
    ax.set_yticklabels(mat.index, fontsize=FONT_TICKS, fontweight='bold')
    #ax.minorticks_on()
    #ax.grid(color='white', linewidth=0.6, visible=True)
    # boundary ticks for grid
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)

    # gridlines only at boundaries
    ax.grid(which='major', visible=False)
    ax.grid(which='minor', color='white', linewidth=0.6)


    ax.set_title(title[3:], fontsize=FONT_TITLE+8, fontweight='bold', pad=12)
    ax.set_xlabel("Disorder", fontsize=FONT_TITLE+8, labelpad=-2)
    ax.set_ylabel("Treatment", fontsize=FONT_TITLE+8)
    panel_letter = title.split("—")[0].strip()
    ax.text(-0.08,1.03,panel_letter,transform=ax.transAxes,fontsize=FONT_TITLE+10,fontweight='bold')

# vertical colorbar — narrow and top-left
cbar_ax = fig.add_axes([0, 0.2, 0.02, 0.5])  # [left, bottom, width, height] in figure fraction
mpl.colorbar.ColorbarBase(cbar_ax, cmap=cmap_cont, norm=norm, orientation='vertical')
cbar_ax.set_title("User rating on \nDrugs.com", fontsize=FONT_TICKS+10, pad=15)  # optional line break for space
cbar_ax.tick_params(labelsize=FONT_TICKS+10)

# included/no rating legend
# included/no rating legend (upper-left corner)
legend_ax = fig.add_axes([-0.03, 0.94, 0.30, 0.06])  # x, y, width, height
legend_ax.axis('off')

legend_items = [
    Patch(facecolor=GRAY_NOT_INCLUDED, edgecolor='k',
          label='Not indicated for this disorder (no entry in dataset)'),
    
    Patch(facecolor=PALE_LEMON_INCLUDED, edgecolor='k',
          label='Indicated in dataset, but no user ratings'),
    
    Patch(facecolor=cmap_cont(0.95), edgecolor='k',
          label='Indicated and user-rated (rating = intensity)')
]


legend_ax.legend(handles=legend_items, loc='center left', frameon=False, fontsize=25)


# right column treatment mapping
# right column treatment mapping (two columns, shifted right, larger font)
map_ax = fig.add_subplot(gs[:, 2])
map_ax.axis('off')

# Panel letter for treatment map (F)
map_ax.text(-0.4, 1.05, "F", transform=map_ax.transAxes,
            fontsize=FONT_TITLE+10, fontweight='bold')

# Increase font size by +5
FONT_MAP_NEW = FONT_MAP + 10

map_lines = [f"{sc}: {mapping_short_to_full[sc].replace(" Cognitive Behavioral Therapy", " CBT")
                      .replace("Contingency Management and Community", "CM and  Community")
                      .replace("Cognitive Behavioral Therapy for","CBT for")
                      .replace("Cognitive Behavioral Therapy and", "CBT and")
                      }"
             for sc in sorted(mapping_short_to_full.keys(), key=lambda s: (len(s), s))]

# Split into two columns
mid = len(map_lines) // 2
col1 = "\n".join(map_lines[:mid])
col2 = "\n".join(map_lines[mid:])

# Title
title_text = "Treatments (Abbreviation: Full name)\n------------------------------------"

# Place text slightly to the right 
map_ax.text(0.5, 1.05, title_text, va='top', ha='left',
            fontsize=FONT_MAP_NEW, family='monospace', weight="bold")

# Two columns side by side
map_ax.text(-0.4, 1, col1, va='top', ha='left',
            fontsize=FONT_MAP_NEW, family='monospace', weight="bold")

map_ax.text(2.2, 1, col2, va='top', ha='left',
            fontsize=FONT_MAP_NEW, family='monospace', weight="bold")



# disorder mapping below panels — horizontal with automatic wrapping
disorder_ax = fig.add_axes([0.1, 0, 0.75, 0.06])  # leave some space below heatmaps
disorder_ax.axis('off')

# Panel letter for disorder map (E)
disorder_ax.text(0, 1, "E", transform=disorder_ax.transAxes,
                 fontsize=FONT_TITLE+10, fontweight='bold')

# prepare the text: acronyms → full name separated by |

disorder_title="Disorders (Abbreviation: Full name)\n-----------------------------------"
disorder_ax.text(0, 0.5, disorder_title, va='center', ha='left',
                 fontsize=FONT_DISORDER_MAP+10, fontweight='bold', family='monospace')


disorder_lines=([f"{acr}: {disorders_full_map.get(acr, acr)}" for acr in disorders_acr])
disorder_text = " | ".join(disorder_lines)

# wrap the text to a fixed character width (~120–150 chars per line depending on figure width)
wrapped_text = "\n".join(textwrap.wrap(disorder_text, width=103))

disorder_ax.text(0, -1, wrapped_text, va='center', ha='left',
                 fontsize=FONT_DISORDER_MAP+10, fontweight='bold', family='monospace')


# save
plt.tight_layout(rect=[0,0.08,0.98,0.98])
png_out=os.path.join(OUT_DIR,"heatmaps.png")
pdf_out=os.path.join(OUT_DIR,"heatmaps.pdf")
plt.savefig(png_out,dpi=DPI,bbox_inches="tight")
plt.savefig(pdf_out,dpi=900,bbox_inches="tight")
plt.show()

print("Saved:", png_out, pdf_out)
