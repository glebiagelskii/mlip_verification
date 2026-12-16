import os, pathlib, numpy as np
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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
apply_figure_style(sizes=(9,8,7)); plt.rcParams["savefig.bbox"]="standard"; plt.rcParams["mathtext.fontset"]="dejavusans"
# Methods: graphical_abstract.png, graphical_abstract.svg
# 1. Schematic, no data: a model's life cycle (trained, repaired, quantised); each model carries a property certificate (repulsive wall) and each edit a difference certificate over a box B.
# 2. Curves are illustrative sketches of U(r), not model outputs.
W,H=7.2,2.9
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis("off"); ax.set_aspect("equal")
r=np.linspace(0,1,300)
wall=lambda r: 0.05+1.5*np.exp(-6*(r-0.2)); holey=lambda r: wall(r)/(1+np.exp(-(r-0.26)/0.03))
C="#1F4E79"; R="#C0392B"; BL=("#D6EAF8","#2E86C1")
def sketch(px,py,pw,ph,f,ghost=None,wiggle=False):
    ax.plot([px,px,px+pw],[py+ph,py,py],color="#7F8C8D",lw=0.6)
    if ghost is not None:
        y=ghost(r); m=y<=1; ax.plot(px+pw*r[m],py+ph*y[m],color="#AAB7B8",lw=0.9,ls=(0,(2,1.2)))
    y=f(r)+(0.004*np.sin(45*r) if wiggle else 0); m=y<=1; ax.plot(px+pw*r[m],py+ph*y[m],color=C,lw=1.3)
    ax.text(px+pw,py-0.05,"r",ha="right",va="top",fontsize=7,color="#555",style="italic")
    ax.text(px-0.04,py+ph,"U",ha="right",va="top",fontsize=7,color="#555",style="italic")
nodes=[(0.2,"Trained\n(original)",holey,None,False,False),(2.75,"Repaired\n(fine-tuned)",wall,holey,False,True),(5.3,"Quantised\n(deployed)",wall,None,True,True)]
bw,bh,by=1.7,1.75,0.75
for x,title,f,ghost,wig,ok in nodes:
    ax.add_patch(FancyBboxPatch((x,by),bw,bh,boxstyle="round,pad=0,rounding_size=0.08",fc="white",ec="#5D6D7E",lw=1.0))
    ax.text(x+bw/2,by+bh-0.1,title,ha="center",va="top",fontsize=8.5,linespacing=1.05,fontweight="bold" if False else "normal")
    sketch(x+0.3,by+0.48,1.1,0.72,f,ghost,wig)
    if not ok: ax.plot(x+0.3+1.1*0.2,by+0.48+0.72*holey(np.array([0.2]))[0],"x",color=R,ms=5,mew=1.3)
    fc,ec=(BL if ok else ("#FADBD8",R))
    ax.add_patch(FancyBboxPatch((x+0.12,by+0.1),bw-0.24,0.26,boxstyle="round,pad=0,rounding_size=0.06",fc=fc,ec=ec,lw=0.8))
    ax.text(x+bw/2,by+0.23,(r"no hole: $\partial_r U \leq 0$ proven" if ok else "hole found below r*"),ha="center",va="center",fontsize=7.5,color="#222")
for (x,_,_,_,_,_),ed,lab in zip(nodes[:2],["fine-tune","quantise"],[r"$|E' - E| \leq \varepsilon_1$",r"$|E_Q - E'| \leq \varepsilon_2$"]):
    x1,x2=x+bw+0.06,x+2.55-0.06; yy=by+bh*0.55
    ax.add_patch(FancyArrowPatch((x1,yy),(x2,yy),arrowstyle="-|>",mutation_scale=10,color="#2E86C1",lw=1.4))
    ax.text((x1+x2)/2,yy+0.09,ed,ha="center",va="bottom",fontsize=7.5,color="#1F4E79")
    ax.text((x1+x2)/2,yy-0.09,lab,ha="center",va="top",fontsize=7.5,color="#1F4E79")
    ax.text((x1+x2)/2,yy-0.33,"on box B",ha="center",va="top",fontsize=7,color="#1F4E79")
ax.add_patch(FancyArrowPatch((0.2+bw/2,by-0.02),(5.3+bw/2,by-0.02),connectionstyle="arc3,rad=0.18",arrowstyle="-|>",mutation_scale=9,color="#7F8C8D",lw=1.0,ls=(0,(3,2))))
ax.text(W/2,0.12,r"chain: $\varepsilon \leq \varepsilon_1 + \varepsilon_2$, or certify the two ends directly",ha="center",va="center",fontsize=7.5,color="#555")
ax.text(W/2,H-0.12,"Proofs, not probes: every model and every edit carries a certificate",ha="center",va="top",fontsize=9.5)
fig.savefig("graphical_abstract.png")
plt.rcParams["svg.fonttype"]="none"
fig.savefig("graphical_abstract.svg")
print({k:v for k,v in render_check(fig,bbox_inches="standard",final_width_in=7.2,min_pt=7).items() if v} or "nothing found"); plt.close(fig)

from PIL import Image
im=Image.open("graphical_abstract.png"); im.crop((0,300,1100,1000)).save(os.environ["CS_WORKDIR"]+"/.cache/crop_ga.png")
