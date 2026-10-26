import re, math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple


CSV_PATH = "treatments.csv"
OUTPUT_PNG = "effect_network_radial.png"
MAX_NODE_BASE = 1
MIN_OUTER_R = 0


AGE_COLORS = {"c":"#FFB347", "a":"#FFD700", "A":"#87CEFA", "E":"#C71585"}

# ---------- Helpers ----------
def parse_float(x):
    if pd.isna(x): return None
    try: return float(str(x).strip())
    except:
        s = re.sub(r"[^\d\.\-\+eE]", " ", str(x))
        m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
        return float(m.group(0)) if m else None

def parse_ci(ci_text):
    if pd.isna(ci_text): return (None,None)
    s = str(ci_text)
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if len(nums)>=2: return (float(nums[0]), float(nums[1]))
    if len(nums)==1: return (float(nums[0]), float(nums[0]))
    return (None,None)

def detect_age_group(age_text):
    if not age_text or pd.isna(age_text): return []
    s = str(age_text).replace(" ","").replace("to","-").lower()
    groups=[]
    if s=="all": return ["c","a","A","E"]
    if "-" in s:
        lo,hi = map(int,re.findall(r"\d+",s))
        if lo<=12: groups.append("c")
        if lo<=17<=hi or (lo<=17 and hi>=13): groups.append("a")
        if lo<=65<=hi or (lo<=65 and hi>18): groups.append("A")
        if hi>65: groups.append("E")
        return groups
    if s.startswith(">="):
        least= int(s[2:])
        if 18 <= least <= 60:
            return ['A']
        if least>65:
            return ['E']
        if least>=12:
            return ["a", "A"]
        if least<12:
            return ["c","a","A"]
    return []

def treatment_blocks_from_row(row, max_t=10):
    blocks=[]
    for i in range(1,max_t+1):
        name_col = f"Treatment_{i}"
        if name_col not in row.index: continue
        name = row.get(name_col)
        if pd.isna(name) or str(name).strip()=="": continue
        t={}
        keys=["Treatment","Purpose","Type","FDA_Application_No","Source",
              "Users_Rating","Users_Rating_Source","Effect_Size_SMD","95%_CI",
              "Effect_Size_Estimator","Effect_Size_Control","Effect_Size_Age_Group",
              "Effect_Size_Outcome","Effect_Size_k_Studies","Effect_Size_n_Comparisons",
              "Effect_Size_N_Participants","Effect_Size_Source","Side_Effects_Limitations",
              "Warnings","Side_Effects_Limitations_Warnings_Source"]
        for k in keys:
            col = f"{k}_{i}" if k!="Treatment" else f"Treatment_{i}"
            t[k]=row.get(col) if col in row.index else None
        t["Effect_Size_SMD_num"]=parse_float(t.get("Effect_Size_SMD"))
        t["CI_low"], t["CI_high"]=parse_ci(t.get("95%_CI"))
        t["k_studies"]=int(parse_float(t.get("Effect_Size_k_Studies") or 0) or 0)
        t["n_comparisons"]=int(parse_float(t.get("Effect_Size_n_Comparisons") or 0) or 0)
        t["N_participants"]=int(parse_float(t.get("Effect_Size_N_Participants") or 0) or 0)
        t["Age_Group_Parsed"]=detect_age_group(t.get("Effect_Size_Age_Group"))
        blocks.append(t)
    return blocks

def pick_treatment_color_by_control(control_text, estimator_text):
    c = (control_text or "").strip().lower()
    est = (estimator_text or "").lower()
    if "placebo" in c: return "#9fc5f8"
    if "waitlist" in c: return "#40e0d0"
    if "inactive" in c: return "lightgray"
    if "active" in c: return "#C3A6FF"
    if "pre-post" in c or "pre post" in c or "prepost" in c: return "pink"
    if "mix" in c: return "#D2B48C"
    if "tau" in c: return "orange"
    if "gradual tapering" in c: return "blue"
    if "no treatment" in c: return "#E6DAF7"
    return "black"

def edge_style_from_purpose(purpose):
    if purpose is None: return ("--","black")
    p = str(purpose).strip().lower()
    if p.startswith("core"): return ("-","blue")
    if p.startswith("comorbid"): return ("--","brown")
    if p.startswith("management"): return ("--","purple")
    return ("--","black")

# ---------- Node Drawing ----------
def draw_radial_node(ax, center, outer_radius, name, smd, ci_low, ci_high,
                     estimator, control, k, ncomp, nparticipants, outcome, age_group_letters=[],
                     disorder_pos=(0,0)):
    x,y=center
    border_color=pick_treatment_color_by_control(control, estimator)
    #print(border_color)
    circ_outer=Circle((x,y), radius=outer_radius, linewidth=2.4,
                      edgecolor=border_color, facecolor='white', zorder=5)
    ax.add_patch(circ_outer)

    # Convert multi-word name to initials
    if name and " " in name.lower().replace(" (adjunct)",""):
        if "Electroconvulsive Therapy" in name:
            name= name.replace("Electroconvulsive Therapy","ECT")

        if not "Reprocessing" in name:
            name = name.replace("and", "+")
        else:
            name = name.replace(" and","")


        if not "Ketamine" in name and not "Esketamine" in name and not "ECT" in name:
            name = "".join([w[0].upper() if w != "(Adjunct)" else "(adj)" for w in name.split()])
    name = name.replace("(Adjunct)","(adj)")
    name = name.replace("(adjunct)","(adj)")

    def eff_to_r(e):
        if e is None: return None
        hi=ci_high if ci_high is not None else max(e,0.1)
        denom=(hi - (-1.0))
        if denom==0: return outer_radius*0.4
        return (e - (-1.0))/denom*outer_radius

    if ci_high is None: ci_high=max(smd,0.1) if smd is not None else 0.5
    r_low=eff_to_r(ci_low if ci_low is not None else smd)
    r_high=eff_to_r(ci_high)
    r_low=max(0.0,min(r_low if r_low else 0.0,outer_radius))
    r_high=max(r_low,min(r_high if r_high else outer_radius,outer_radius))
    zero_r=eff_to_r(0.0)

    # CI coloring
    if ci_low is not None and ci_low < 0 and zero_r is not None and zero_r > r_low:
        # ---- Yellow region: from r_low → zero_r ----
        ann_yellow = Circle((x, y), radius=zero_r, facecolor='yellow', edgecolor='none', zorder=8)
        ax.add_patch(ann_yellow)
        mask_yellow = Circle((x, y), radius=r_low, facecolor='white', edgecolor='none', zorder=9)
        ax.add_patch(mask_yellow)
        
        

        # ---- GREEN region: from zero_r → r_high ----
        if r_high > zero_r:
            ann_green = Circle((x, y), radius=r_high, facecolor=border_color, edgecolor='none', zorder=6)
            ax.add_patch(ann_green)
            mask_green = Circle((x, y), radius=zero_r, facecolor='white', edgecolor='none', zorder=7)
            ax.add_patch(mask_green)

    else:
        if r_high>r_low:
            ann_outer=Circle((x,y), radius=r_high, facecolor=border_color, linewidth=0, zorder=6)
            ax.add_patch(ann_outer)
            mask=Circle((x,y), radius=r_low, facecolor='white', linewidth=0, zorder=7)
            ax.add_patch(mask)

    # SMD red ring
    if smd is not None:
        r_smd=eff_to_r(smd) or 0.0
        r_smd=max(0.0,min(r_smd,outer_radius))
        smd_ring=Circle((x,y), radius=r_smd, facecolor='none', edgecolor='red', linewidth=1.6, zorder=12)
        ax.add_patch(smd_ring)

    # zero effect dotted circle
    if -1.0<=0.0<=ci_high:
        r_zero=eff_to_r(0.0)
        if r_zero is not None and 0<=r_zero<=outer_radius:
            ring=Circle((x,y), radius=r_zero, edgecolor='black', facecolor='none',
                        linestyle='dotted', linewidth=1.0, zorder=11)
            ax.add_patch(ring)

    # Treatment name center
    final_y=0
    if outer_radius<1 and len(str(name))>3:
        final_y=y-outer_radius-0.2
    else:
        final_y=y-0.1
    ax.text(x,final_y,str(name),ha='center',va='center',fontsize=9,zorder=50,wrap=True, weight="bold")


    # ---- Radial scale line (from -1 outward) ----
    # radial line from center to outer edge (12 o'clock)
    # tick labels along the line
    # ---- Radial scale line (from slightly after -1 outward) ----
    vals = [-1, 0, ci_high]
    labels = ["-1", "0", f"{ci_high:.2f}"]

    angle = np.pi/6  # 30° in radians
    start_r = eff_to_r(-1) + 0  # small offset so line starts after -1
    end_r = outer_radius

    # draw line
    ax.plot([x + start_r*np.cos(angle), x + end_r*np.cos(angle)],
            [y + start_r*np.sin(angle), y + end_r*np.sin(angle)],
            color='black', linewidth=0.2, zorder=40,linestyle="-")

    # draw labels
    for val, lab in zip(vals, labels):
        r = eff_to_r(val)
        if r is None:
            continue
        tx = x + r*np.cos(angle)
        ty = y + r*np.sin(angle)
        
        # Slightly lift the -1 tick to avoid overlapping node text
        if val ==-1:
            ty += 0.1
            tx +=0
        elif val==0:
            #tx+=0.05
            ty+=0.05
        elif val>0:
            tx+=0.12

        ax.text(tx, ty, lab, ha='center', va='bottom', fontsize=6, zorder=42)




    # Age group indicators above node
    n=len(age_group_letters)
    spacing=0.4
    start_x=x-(n-1)/2*spacing
    for i,letter in enumerate(age_group_letters):
        color=AGE_COLORS.get(letter,'orange')
        ax.plot(start_x+i*spacing, y+outer_radius+0.1, marker='o', markersize=10,
                markerfacecolor=color, markeredgecolor='black', zorder=14)
        ax.text(start_x+i*spacing, y+outer_radius+0.1, letter, fontsize=8, ha='center', va='center', fontweight='bold', zorder=15)

    # Outcome placement based on node relative to disorder
    dx = 0; dy = 0
    if x > disorder_pos[0]+0.05: dx = outer_radius + 0.15
    elif x < disorder_pos[0]-0.05: dx = -(outer_radius + 0.15)

    # Base vertical offset
    if y > disorder_pos[1]+0.05: 
        dy = outer_radius + 0
    elif y < disorder_pos[1]-0.05: 
        dy = -(outer_radius + 0)


    # Build SMD + CI text (blue)
    smd_text = estimator+"'"
    if 'Cohen' in estimator: smd_text+="s d"
    else: smd_text+=" g"
    if smd is not None:
        smd_text += f"={smd:.2f}"
        if ci_low is not None or ci_high is not None:
            ci_parts = []
            if ci_low is not None: ci_parts.append(f"{ci_low:.2f}")
            if ci_high is not None: ci_parts.append(f"{ci_high:.2f}")
            smd_text += ", [" + ", ".join(ci_parts) + "]"
            

    # Build sample size text
    sample_parts = []
    if k and int(k)!=0: sample_parts.append(f"k = {int(k)}")
    if ncomp and int(ncomp)!=0: sample_parts.append(f"n = {int(ncomp)}")
    if nparticipants and int(nparticipants)!=0: sample_parts.append(f"N = {int(nparticipants)}")
    sample_text = ", ".join(sample_parts) if sample_parts else ""

    # Determine line spacing
    line_spacing = 0.4
    extra_offset = 0.25  # extra margin for north/south nodes

    # Vertical alignment and positions
    if dx == 0 and dy > 0:  # directly north
        va = 'bottom'
        start_y = y + dy + extra_offset + 0.9
        line_positions = [start_y, start_y - line_spacing, start_y - 2*line_spacing]
    elif dx == 0 and dy < 0:  # directly south
        va = 'top'
        start_y = y + dy - extra_offset
        line_positions = [start_y, start_y - line_spacing, start_y - 2*line_spacing]
    else:
        va = 'center'
        start_y = y + dy
        line_positions = [start_y, start_y - line_spacing, start_y - 2*line_spacing]

    # Horizontal alignment
    ha = 'center' if dx == 0 else ('left' if dx > 0 else 'right')

    # Draw texts, reduce some..
    if "manic symptom severity, depression severity, and global illness impression" in outcome:
        outcome = "mania, depression, and global illness" 
    elif "change in PGD symptoms from pre- to postintervention" in outcome:
        outcome = "change in PGD symptoms"
    elif "overall change in schizophrenia symptoms" in outcome:
        outcome= "change in schizophrenia symptoms"
    elif "Problematic Mobile Phone Use (PMPU) scores" in outcome:
        outcome = "Problematic Mobile Phone Use scores"
    ax.text(x+dx, line_positions[0], str(outcome or ""), ha=ha, va=va, fontsize=7, fontweight='bold', zorder=11)
    ax.text(x+dx, line_positions[1], smd_text, ha=ha, va=va, fontsize=7, fontweight='bold', color='blue', zorder=11)
    ax.text(x+dx, line_positions[2], sample_text or "", ha=ha, va=va, fontsize=7, fontweight='bold', zorder=11)



    # ---- FDA approval check mark ----
    # Green ✓ + "FDA" if FDA_Application_No is not empty
    fda_number = None
    if hasattr(t := None, 'get'):
        pass  # ignore accidental shadowing
    try:
        # You passed meta earlier, so name and other fields must come from the parent.
        # We retrieve FDA_Application_No via a hack: search in name's base dataset scope.
        # The caller will pass it cleanly—see "Main" section below.
        pass
    except:
        pass

    # The correct variable is provided externally (see fix below)
    # This variable should be passed as: fda_application_no=meta["FDA_Application_No"]

    # Draw FDA check (caller supplies fda_application_no)
    if hasattr(draw_radial_node, "_fda_no") and draw_radial_node._fda_no not in (None, "", "nan", "NaN","0") and not pd.isna(draw_radial_node._fda_no):
        print(draw_radial_node._fda_no)
        # Place check mark ABOVE the node, slightly outside outer_radius
        fx = x
        fy = y + outer_radius + 0.45

        ax.text(
            fx, fy,
            "✔️",             # checkmark alone
            fontsize=16,      # make THIS big
            fontweight="bold",
            ha="center",
            va="center",
            color="green",
            zorder=200,
        )

        ax.text(
            fx + 0.14, fy,     # slight offset so they don't overlap
            "FDA",
            fontsize=7,        # smaller text
            fontweight="bold",
            ha="left",
            va="center",
            color="green",
            zorder=200,
        )





# ---------- Main ----------
def main():
    disorders_n = 30
    df = pd.read_csv(CSV_PATH, dtype=str)
    if df.shape[0] < 1:
        raise RuntimeError("CSV must contain at least one data row.")

    selected_disorders=[0,10,13, 5, 7, 19, 25, 27, 28, 16]
    for d in range(disorders_n):
        if d not in selected_disorders:
            continue

        included_legend_items=[]

        row = df.iloc[d]
        acronym = row.get("Acronym", "Disorder")
        treatments = treatment_blocks_from_row(row, max_t=10)

        for t in treatments:
            if t["Age_Group_Parsed"] not in included_legend_items:
                included_legend_items.extend(t["Age_Group_Parsed"])
                


        # Skip treatments with invalid SMD or CI for plotting
        valid_treatments = []
        for t in treatments:
            smd = t.get("Effect_Size_SMD_num")

            # drop outlayer
            # if t.get("CI_high")==None or t.get("CI_high")> 2.5:
            #      continue
            if not pd.isna(t.get("Effect_Size_k_Studies") ) and int(t.get("Effect_Size_k_Studies"))<3:
                    continue
            if not pd.isna(t.get("Effect_Size_n_Comparisons") ) and int(t.get("Effect_Size_n_Comparisons"))<3:
                    continue

            ci_low = t.get("CI_low")
            ci_high = t.get("CI_high")
            
            if smd in (None, 0) or ci_low in (None, 0) or ci_high in (None, 0):
                t["_skip_draw"] = True
            else:
                t["_skip_draw"] = False
            
            valid_treatments.append(t)

        # Graph
        G = nx.Graph()
        center_node = acronym
        G.add_node(center_node, kind='disorder')
        for i, t in enumerate(valid_treatments):
            tname = t.get("Treatment") or f"Treatment_{i+1}"
            node_id = f"{tname}___{i+1}"
            G.add_node(node_id, kind='treatment', meta=t)
            # Only add edge if node will be drawn
            if not t["_skip_draw"]:
                G.add_edge(center_node, node_id, purpose=t.get("Purpose"))

        # Positions
        n = len(valid_treatments)
        deltas = []
        for t in valid_treatments:
            ci_h = t.get("CI_high")
            smd = t.get("Effect_Size_SMD_num")
            if ci_h is None or ci_h == 0:
                ci_h = max(smd or 0.5, 0.5)
            deltas.append(max(0.0, ci_h - (-1.0)))

        max_delta = max(deltas) if deltas else 1.0
        scale = MAX_NODE_BASE / max_delta if max_delta > 0 else 1.0

        # Layout radius
        extra_margin = max(
            max(MIN_OUTER_R, (t["CI_high"] - (-1.0)) * scale * 2 if t["CI_high"] not in (None, 0) else MIN_OUTER_R)
            for t in valid_treatments
        )
        R_layout = 5.5 + extra_margin
        positions = {center_node: (0.0, 0.0)}
        for i, t in enumerate(valid_treatments):
            theta = 2 * math.pi * i / max(1, n)
            positions[f"{t.get('Treatment')}___{i+1}"] = (R_layout * math.cos(theta), R_layout * math.sin(theta))

        fig, ax = plt.subplots(figsize=(12, 9))
        ax.set_aspect('equal')
        ax.axis('off')

        # Edges: only draw edges to nodes that are not skipped
        for u, v, data in G.edges(data=True):
            tnode = v if u == center_node else u
            t_meta = G.nodes[tnode].get("meta", {})
            if t_meta.get("_skip_draw"):  # skip edges to skipped nodes
                continue
            x1, y1 = positions[center_node]
            x2, y2 = positions[tnode]
            linestyle, ecolor = edge_style_from_purpose(data.get("purpose", ""))

            if "(" in data.get("purpose", ""):
                included_legend_items.append(data.get("purpose", "")[:data.get("purpose", "").index("(")-1])
            else:
                included_legend_items.append(data.get("purpose", ""))

            ax.plot([x1, x2], [y1, y2], linestyle=linestyle, color=ecolor, linewidth=1.2, zorder=2)
            
            # ---- ADD TEXT ON EDGE ----
            label = data.get("purpose", "").replace("episodes","ep.").replace("symptoms","sym.")     # Or whatever metadata your edge has
            
            if "(" in label:
                xm = (x1 + x2) / 2               # midpoint x
                ym = (y1 + y2) / 2               # midpoint y

                ax.text(
                        xm, ym, label[label.index("(")+1: label.index(")")],
                        fontsize=8,
                        color="black",
                        ha="center", va="center",
                        zorder=5,
                        bbox=dict(facecolor="white", edgecolor="none")
                    )


        # Disorder node
        center_radius = 0.6
        circ = Circle(positions[center_node], center_radius * 2, linewidth=3, edgecolor='maroon', facecolor='maroon', zorder=15)
        ax.add_patch(circ)
        ax.text(positions[center_node][0], positions[center_node][1], acronym,
                ha='center', va='center', fontsize=10, fontweight='bold', color='white', zorder=16)

        # Treatment nodes
        for i, t in enumerate(valid_treatments):
            if t.get("_skip_draw"):
                continue
            node_id = f"{t.get('Treatment')}___{i+1}"
            pos = positions[node_id]
            ci_low, ci_high = t["CI_low"], t["CI_high"]
            smd = t["Effect_Size_SMD_num"]
            estimator = t["Effect_Size_Estimator"]
            control = t["Effect_Size_Control"]
            k = t["k_studies"]
            ncomp = t["n_comparisons"]
            npts = t["N_participants"]
            outcome = t["Effect_Size_Outcome"]
            age_groups = t["Age_Group_Parsed"]

            if ci_high is None:
                ci_high = max(smd, 0.2) if smd else 0.5
            delta = max(0.01, ci_high - (-1.0))
            ci_scale = 2
            outer_r =  max(MIN_OUTER_R, delta * scale * ci_scale)

            meta = t
            draw_radial_node._fda_no = meta.get("FDA_Application_No")

            draw_radial_node(ax, pos, outer_r, t["Treatment"], smd, ci_low, ci_high,
                             estimator, control, k, ncomp, npts, outcome,
                             age_group_letters=age_groups, disorder_pos=positions[center_node])
            
            included_legend_items.append(control)
            if ci_low<0:
                included_legend_items.append("yellow")

        xs = [p[0] for p in positions.values()]
        ys = [p[1] for p in positions.values()]
        margin = 3.2
        ax.set_xlim(min(xs) - margin, max(xs) + margin)
        ax.set_ylim(min(ys) - margin, max(ys) + margin)

        # Legend (unchanged)
        # legend_elems=[
        #     Line2D([0],[0],color='blue',lw=2,linestyle='-',label='purpose: core symptoms'),
        #     Line2D([0],[0],color='brown',lw=2,linestyle='--',label='purpose: comorbid condition'),
        #     Line2D([0],[0],color='purple',lw=2,linestyle='--',label='purpose: management'),
        #     #Line2D([0],[0],color='black',lw=1.5,linestyle='--',label='other'),
        #     Line2D([0],[0],marker='o',markersize=8,markerfacecolor='none',markeredgecolor='red',linewidth=0,label='SMD'),
        #     Line2D([0],[0],color='black',lw=1.0,linestyle='dotted',label='0-effect size'),
        #     Line2D([0], [0], color="#9fc5f8", linewidth=6, linestyle='-', label='95% CI, placebo control'),
        #     Line2D([0], [0],color="#C3A6FF", linewidth=6, linestyle='-', label='95% CI, active control'),
        #     Line2D([0], [0], color="#40e0d0", linewidth=6, linestyle='-', label='95% CI, waitlist control'),
        #     Line2D([0], [0], color="lightgray", linewidth=6, linestyle='-', label='95% CI, inactive control'),
        #     Line2D([0], [0], color="pink", linewidth=6, linestyle='-', label='95% CI, pre–post'),
        #     Line2D([0], [0], color="#D2B48C", linewidth=6, linestyle='-', label='95% CI, mix control'),
        #     Line2D([0], [0], color="orange", linewidth=6, linestyle='-', label='95% CI, TAU control'),
        #     Line2D([0], [0], color="#E6DAF7", linewidth=6, linestyle='-', label='95% CI, no treatment comparison'),
        #     Line2D([0], [0], color="blue", linewidth=6, linestyle='-', label='95% CI, gradual tapering only comparison'),
        #     Line2D([0],[0],marker='o',markersize=8,markerfacecolor=AGE_COLORS["c"],markeredgecolor='black',label='c: children',linestyle='None'),
        #     Line2D([0],[0],marker='o',markersize=8,markerfacecolor=AGE_COLORS["a"],markeredgecolor='black',label='a: adolescents',linestyle='None'),
        #     Line2D([0],[0],marker='o',markersize=8,markerfacecolor=AGE_COLORS["A"],markeredgecolor='black',label='A: adults',linestyle='None'),
        #     Line2D([0],[0],marker='o',markersize=8,markerfacecolor=AGE_COLORS["E"],markeredgecolor='black',label='E: elderly',linestyle='None'),
        #     Line2D([0], [0], color="yellow", linewidth=6, linestyle='-', label='negative 95% CI portion'),
        # ]

        legend_elems=[]
        if "core" in included_legend_items:
                legend_elems.append(Line2D([0],[0],color='blue',lw=2,linestyle='-',label='purpose: core symptoms'))
        if "comorbid" in included_legend_items:
                legend_elems.append(Line2D([0],[0],color='brown',lw=2,linestyle='--',label='purpose: comorbid condition'))
        if "management" in included_legend_items:
                legend_elems.append(Line2D([0],[0],color='purple',lw=2,linestyle='--',label='purpose: management'))

        legend_elems.append(Line2D([0],[0],marker='o',markersize=8,markerfacecolor='none',markeredgecolor='red',linewidth=0,label='SMD'))
        legend_elems.append(Line2D([0],[0],color='black',lw=1.0,linestyle='dotted',label='0-effect size'))
        if "placebo" in included_legend_items:
            legend_elems.append(Line2D([0], [0], color="#9fc5f8", linewidth=6, linestyle='-', label='95% CI, placebo control'))
        if "waitlist" in included_legend_items:
            legend_elems.append(Line2D([0], [0], color="#40e0d0", linewidth=6, linestyle='-', label='95% CI, waitlist control'))
        if "inactive" in included_legend_items:
            legend_elems.append(Line2D([0], [0], color="lightgray", linewidth=6, linestyle='-', label='95% CI, inactive control'))
        for l in included_legend_items:
            if l=="active":
                legend_elems.append(Line2D([0], [0],color="#C3A6FF", linewidth=6, linestyle='-', label='95% CI, active control'))
                break
        if "pre-post" in included_legend_items:
            legend_elems.append(Line2D([0], [0], color="pink", linewidth=6, linestyle='-', label='95% CI, pre–post'))
        if "mix" in included_legend_items:
            legend_elems.append(Line2D([0], [0], color="#D2B48C", linewidth=6, linestyle='-', label='95% CI, mix control'))
        if "TAU" in included_legend_items:
            legend_elems.append(Line2D([0], [0], color="orange", linewidth=6, linestyle='-', label='95% CI, TAU (meds) control'))
        if "no treatment" in included_legend_items:
            legend_elems.append(Line2D([0], [0], color="#E6DAF7", linewidth=6, linestyle='-', label='95% CI, no treatment comparison'))
        if "gradual tapering" in included_legend_items:
            legend_elems.append(Line2D([0], [0], color="blue", linewidth=6, linestyle='-', label='95% CI, gradual tapering only comparison'))
        if "c" in included_legend_items:
            legend_elems.append(Line2D([0],[0],marker='o',markersize=8,markerfacecolor=AGE_COLORS["c"],markeredgecolor='black',label='c: children',linestyle='None'))
        if "a" in included_legend_items:
            legend_elems.append(Line2D([0],[0],marker='o',markersize=8,markerfacecolor=AGE_COLORS["a"],markeredgecolor='black',label='a: adolescents',linestyle='None'))
        if "A" in included_legend_items:
            legend_elems.append(Line2D([0],[0],marker='o',markersize=8,markerfacecolor=AGE_COLORS["A"],markeredgecolor='black',label='A: adults',linestyle='None'))
        if "E" in included_legend_items:
            legend_elems.append(Line2D([0],[0],marker='o',markersize=8,markerfacecolor=AGE_COLORS["E"],markeredgecolor='black',label='E: elderly',linestyle='None'))
        if "yellow" in included_legend_items:
            legend_elems.append(Line2D([0], [0], color="yellow", linewidth=6, linestyle='-', label='negative 95% CI portion'))


        ax.legend(handles=legend_elems, loc='upper left', bbox_to_anchor=(0.95, 1.05), fontsize=8, framealpha=0.95)

        plt.title(f"{row.get("Disorder")} ({acronym})", fontsize=18, weight="bold")

        disorder_name=row.get("Disorder").replace("/","_")
        plt.tight_layout()
        plt.savefig("figures2/4/"+disorder_name+".jpg", dpi=800)
        plt.savefig("figures2/4/"+disorder_name+".pdf", format="pdf", dpi=800, bbox_inches='tight')
        print(f"Saved figure to "+disorder_name+".pdf")
        plt.show()

if __name__=="__main__":
    main()
