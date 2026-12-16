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
from matplotlib.patches import Rectangle
apply_figure_style(sizes=(9,8,7))
# Methods: fig1_probe_vs_proof.png, fig1_probe_vs_proof.svg
# 1. Illustration with synthetic pair curves (Morse-like), not MLIP outputs.
# 2. (a) A wall with one narrow dip (a hole: dU/dr > 0 there), scanned at 8 evenly spaced points; the scan looks monotone.
# 3. (b) Branch and bound on dU/dr over the wall: an interval is certified when an upper bound on dU/dr (centre value plus a curvature bound times half-width) is <= 0, otherwise halved down to a minimum width; an interval with a point where dU/dr > 0 is the counterexample.
# 4. (c) An original curve and a 'quantised' copy that differs by a small ripple (amplitude 0.06) plus one narrow, larger deviation, compared at 10 points.
# 5. (d) Per interval, a bound on |U_Q - U| (largest change at sampled points in the interval plus a slope bound times half-width), refined to within 15% of the change found; the band is U +- bound.
C="#1F4E79"; R="#C0392B"; Q="#D35400"; B="#2E86C1"
def morse(r): return 3.0*((1-np.exp(-2.0*(r-1.2)))**2-1)
RH=0.875
def U_hole(r): return morse(r)-0.9*np.exp(-((r-RH)/0.015)**2)
def U_q(r): return morse(r)+0.06*np.sin(23*r)+0.9*np.exp(-((r-1.62)/0.018)**2)
def d(f,x,h=1e-5): return (f(x+h)-f(x-h))/(2*h)
# ---- (b) branch and bound on dU/dr <= 0 over the wall [0.70, 1.05]
WA,WB=0.76,1.12; ivb=[]
def curv(lo,hi): x=np.linspace(lo,hi,17); return 1.3*np.abs(d(lambda y:d(U_hole,y),x,1e-4)).max()+1.0
def bab1(lo,hi):
    c=(lo+hi)/2; ub=d(U_hole,c)+curv(lo,hi)*(hi-lo)/2
    if ub<=0: ivb.append((lo,hi,"ok")); return
    if hi-lo<0.004:
        x=np.linspace(lo,hi,11); ivb.append((lo,hi,"bad" if (d(U_hole,x)>0).any() else "ok")); return
    bab1(lo,c); bab1(c,hi)
for e0,e1 in zip(np.linspace(WA,WB,6)[:-1],np.linspace(WA,WB,6)[1:]): bab1(e0,e1)
# ---- (d) bound |U_q - U| per interval over [0.7, 2.6]
DA,DB=0.70,2.6; ivd=[]
dq=lambda x: U_q(x)-morse(x)
def bab2(lo,hi):
    x=np.linspace(lo,hi,9); seen=np.abs(dq(x)).max(); L=1.3*np.abs(d(dq,np.linspace(lo,hi,33))).max()+0.05
    eps=seen+L*(hi-lo)/2
    xx=np.linspace(lo,hi,201); true=np.abs(dq(xx)).max()
    if eps<=1.15*true+0.01 or hi-lo<0.004: ivd.append((lo,hi,eps)); return
    c=(lo+hi)/2; bab2(lo,c); bab2(c,hi)
for e0,e1 in zip(np.linspace(DA,DB,20)[:-1],np.linspace(DA,DB,20)[1:]): bab2(e0,e1)
print("b intervals",len(ivb),"bad",sum(v[2]=="bad" for v in ivb),"| d intervals",len(ivd),"max eps",round(max(v[2] for v in ivd),3))
r=np.linspace(0.74,2.6,8001)
plt.close('all')
fig,ax=plt.subplots(2,2,figsize=(7.1,5.0),constrained_layout=True)
YL=(-3.6,6.5)
for a in ax.ravel():
    a.set_xlim(0.74,2.6); a.set_ylim(*YL); a.set_xticks([]); a.set_yticks([])
for a in ax[0]: a.set_xlim(0.74,1.35); a.set_ylim(-3.4,4.2)
for a in ax.ravel(): a.set_xlabel("Distance r")
for a in ax[:,0]: a.set_ylabel("Energy U(r)")
# (a)
ax[0,0].plot(r,U_hole(r),color="#444",lw=1.1)
xs=np.arange(0.755,1.33,0.08)
assert np.abs(xs-RH).min()>0.035
ax[0,0].plot(xs,U_hole(xs),"o",color=C,ms=4,zorder=4,label="scan points")
ax[0,0].plot(xs,U_hole(xs),color=C,lw=0.9,ls=(0,(3,2)),zorder=3,label="what the scan sees")
ax[0,0].annotate("narrow hole",xy=(RH,U_hole(RH)),xytext=(0.95,2.6),fontsize=7,color=R,arrowprops=dict(arrowstyle="-|>",color=R,lw=0.7))
ax[0,0].legend(loc="upper right",fontsize=7,frameon=False); ax[0,0].set_title("Scan: the wall looks fine")
# (b)
ax[0,1].plot(r,U_hole(r),color="#444",lw=1.1)
yb=-3.05
for lo,hi,st in ivb:
    col=B if st=="ok" else R
    ax[0,1].add_patch(Rectangle((lo,yb-0.22),hi-lo,0.44,fc=col,ec="white" if hi-lo>0.02 else "none",lw=0.6))
xc=np.linspace(RH-0.02,RH+0.02,4001); xp=xc[np.argmax(d(U_hole,xc))]
ax[0,1].plot(xp,U_hole(xp),"o",color=R,ms=5,mec="white",mew=0.6,zorder=5)
ax[0,1].annotate("counterexample:\nslope > 0",xy=(xp,U_hole(xp)),xytext=(0.97,1.6),fontsize=7,color=R,arrowprops=dict(arrowstyle="-|>",color=R,lw=0.7))
ax[0,1].add_patch(Rectangle((1.12,3.55),0.025,0.3,fc=B,ec="none")); ax[0,1].text(1.155,3.7,r"$\partial_r U \leq 0$ proven",va="center",fontsize=7)
ax[0,1].add_patch(Rectangle((1.12,3.05),0.025,0.3,fc=R,ec="none")); ax[0,1].text(1.155,3.2,"hole found",va="center",fontsize=7)
ax[0,1].set_title("Certificate: proves the wall, or finds the hole")
# (c)
ax[1,0].plot(r,morse(r),color="#444",lw=1.6,label="original U")
ax[1,0].plot(r,U_q(r),color=Q,lw=0.9,label=r"quantised $U_Q$")
xs=np.linspace(0.75,2.55,10); ax[1,0].plot(xs,U_q(xs),"o",color=C,ms=4,zorder=4,label="compared points")
ax[1,0].annotate("narrow deviation",xy=(1.62,U_q(1.62)),xytext=(1.85,2.6),fontsize=7,color=Q,arrowprops=dict(arrowstyle="-|>",color=Q,lw=0.7))
ax[1,0].legend(loc="upper right",fontsize=7,frameon=False); ax[1,0].set_title("Sampling: the change looks small")
# (d)
lo_=np.array([v[0] for v in ivd]); ep_=np.array([v[2] for v in ivd]); o=np.argsort(lo_); lo_,ep_=lo_[o],ep_[o]
er=ep_[np.clip(np.searchsorted(lo_,r,side="right")-1,0,len(ep_)-1)]
ax[1,1].fill_between(r,morse(r)-er,morse(r)+er,color="#AED6F1",lw=0)
ax[1,1].plot(r,morse(r),color="#444",lw=1.2); ax[1,1].plot(r,U_q(r),color=Q,lw=0.8)
emax=max(v[2] for v in ivd)
ib=max(ivd,key=lambda v:v[2]); xm=(ib[0]+ib[1])/2
ax[1,1].annotate(r"largest change $\varepsilon$, proven",xy=(xm+0.01,morse(xm)+ib[2]),xytext=(2.15,1.9),fontsize=7,ha="center",arrowprops=dict(arrowstyle="-|>",color="#2E86C1",lw=0.7))
ax[1,1].fill_between([],[],[],color="#AED6F1",label=r"certified: $|U_Q - U| \leq \varepsilon(r)$")
ax[1,1].legend(loc="upper right",fontsize=7,frameon=False)
ax[1,1].set_title(r"Certificate: proves the largest change, $\varepsilon$")
for a,l in zip(ax.ravel(),"abcd"): panel_letter(a,l)
fig.savefig("fig1_probe_vs_proof.png")
plt.rcParams["svg.fonttype"]="none"
fig.savefig("fig1_probe_vs_proof.svg")
print({k:v for k,v in render_check(fig,final_width_in=7.2,min_pt=7).items() if v} or "nothing found"); plt.close(fig)

from PIL import Image
im=Image.open("fig1_probe_vs_proof.png"); im.crop((1440,0,2882,1023)).save(os.environ["CS_WORKDIR"]+"/.cache/crop_b.png"); im.crop((1440,1023,2882,2046)).save(os.environ["CS_WORKDIR"]+"/.cache/crop_d.png")
