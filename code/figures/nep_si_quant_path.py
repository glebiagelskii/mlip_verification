import os, json, pathlib, numpy as np
import glob as _glob
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
apply_figure_style(sizes=(9,8,7))
N=os.environ["CS_WORKDIR"]+"/.cache/nep/quant/"
d=json.load(open(N+"path.json")); c1=json.load(open(N+"cert1.json"))
# Methods: nep_si_quant_path.png
# 1. Published silicon NEP (Si_2022_NEP4_3body) and its five post-training quantised copies (network weights only), as in nep_si_quant_certificates.png.
# 2. Path: one first-shell neighbour of a diamond-lattice Si atom moved along its bond to distance r, all other atoms on their lattice sites; site energy relative to the lattice (r0 = 2.352 A).
# 3. (a) Energy along the path, 1,501 points; dots: certified repulsion radius r* of each model (dE/dr <= 0 proven from r* to 2.25 A, counterexample within 1e-3 A below).
# 4. (b) Per 0.05 A segment: dashed, the largest change caused by quantisation, |[Q(r)-Q(r0)]-[T(r)-T(r0)]|, over 1,501 points and the search; solid, the certified bound on that change over each 0.05 A segment (difference graph with the combined Lemma-1/Taylor relaxation, float64, 1-D branch and bound to within 10% of the largest change found).
S=["fp16","bf16","int8_pc","int8_pt","int4_pc"]; lab={"fp16":"fp16","bf16":"bf16","int8_pc":"int8 per-channel","int8_pt":"int8 per-tensor","int4_pc":"int4 per-channel"}
col={"fp16":"#0072B2","bf16":"#56B4E9","int8_pc":"#009E73","int8_pt":"#E69F00","int4_pc":"#D55E00"}
r=np.array(d["r"]); E0=np.array(d["E_orig"])
rstar={x["model"]:x["certified_r_star"] for x in c1 if x["domain"]=="1-D"}
fig,ax=plt.subplots(1,2,figsize=(7.1,2.9),constrained_layout=True)
ax[0].plot(r,E0,color="black",lw=2.2,label="original",zorder=2)
for s in S:
    E=np.array(d["schemes"][s]["E"]); ax[0].plot(r,E,color=col[s],lw=1.0,label=lab[s],zorder=3)
for i,(name,cc) in enumerate([("original","black")]+[(s,col[s]) for s in S]):
    rs=rstar[name]; E=E0 if name=="original" else np.array(d["schemes"][name]["E"]); y=np.interp(rs,r,E)
    ax[0].plot(rs,y,"o",color=cc,ms=4,zorder=4,mec="white",mew=0.4)
ax[0].set_xlabel("Bond length r (Å)"); ax[0].set_ylabel("Site energy rel. to lattice (eV)")
ax[0].set_xlim(1.1,2.6); ax[0].margins(y=0.05)
ax[0].set_title("The wall and its hole survive quantisation"); ax[0].legend(loc="upper right",fontsize=7,frameon=False)
for s in S:
    sg=d["schemes"][s]["segments"]; xs=[x["lo"] for x in sg]+[sg[-1]["hi"]]
    ax[1].stairs([max(x["max_seen"]*1e3,1e-2) for x in sg],xs,color=col[s],lw=0.9,ls=(0,(2,1.5)))
    ax[1].stairs([x["eps_cert"]*1e3 for x in sg],xs,color=col[s],lw=1.7)
ax[1].annotate("",xy=(d["r_eq"],1000),xytext=(d["r_eq"],450),arrowprops=dict(arrowstyle="<|-",color="#777",lw=0.8,mutation_scale=7))
ax[1].text(d["r_eq"]-0.03,700,r"$r_0$",fontsize=7,color="#777",va="center",ha="right")
ax[1].set_yscale("log"); ax[1].set_ylim(1e-2,1e3); ax[1].yaxis.set_minor_locator(NullLocator())
ax[1].set_yticks([1e-2,1e-1,1,10,100,1000]); ax[1].set_yticklabels(["0.01","0.1","1","10","100","1000"])
ax[1].set_xlim(1.1,2.6); ax[1].set_xlabel("Bond length r (Å)"); ax[1].set_ylabel("Change from original (meV)")
ax[1].plot([],[],color="k",lw=1.6,label="certified bound"); ax[1].plot([],[],color="k",lw=0.9,ls=(0,(2,1.5)),label="largest change found")
ax[1].legend(loc="lower left",fontsize=7,frameon=False)
ax[1].set_title("Certified envelope grows with coarser precision")
for a,l in zip(ax,"ab"): panel_letter(a,l)
fig.savefig("nep_si_quant_path.png")
print({k:v for k,v in render_check(fig,final_width_in=7.2,min_pt=7).items() if v} or "nothing found"); plt.close(fig)
print({k:round(v,4) for k,v in rstar.items()})
