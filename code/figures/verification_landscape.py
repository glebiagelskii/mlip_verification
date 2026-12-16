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
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
apply_figure_style(sizes=(9,8,7)); plt.rcParams["savefig.bbox"]="standard"; plt.rcParams["mathtext.fontset"]="dejavusans"
# Methods: verification_landscape.png, verification_landscape.svg
# 1. Schematic, no data plotted: kinds of certificate, arranged by how alike the compared networks are (columns) and how general the certified domain is (rows); each cell gives the claim and its formal statement.
# 2. Blue now includes the trimer energy floor over a 3-D box (toy BP model) and the certified gap between independently trained models on a 1-D path (toy BP dimers, ANI-2x members). Sketches are illustrative curves and surfaces, not model outputs. Colour marks what this work demonstrates (blue) and what remains open (dashed).
ST={"shown":("#D6EAF8","#2E86C1","-"),"std":("#F2F3F4","#909497","-"),"open":("white","#B3B6B7",(0,(3,2)))}
W,H=7.2,5.0
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis("off"); ax.set_aspect("equal")
x0,cw=1.86,1.30; y0,rh=0.72,0.96; nc,nr=4,4
def rect(c0,c1,r): return x0+c0*cw+0.05, y0+r*rh+0.05, (c1-c0)*cw-0.10, rh-0.10
def cell(c0,c1,r,label,math,st,sketch=None):
    fc,ec,ls=ST[st]; x,y,w,h=rect(c0,c1,r)
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=0.06",fc=fc,ec=ec,lw=0.9,ls=ls))
    tc="#222" if st!="open" else "#555"
    if sketch:
        sketch(x+0.12,y+h*0.42,w-0.24,h*0.50)
        ax.text(x+w/2,y+h*0.27,label,ha="center",va="center",fontsize=7,color=tc)
        ax.text(x+w/2,y+h*0.11,math,ha="center",va="center",fontsize=7.5,color=tc)
    else:
        ax.text(x+w/2,y+h*0.60,label,ha="center",va="center",fontsize=7.5,color=tc,linespacing=1.2)
        ax.text(x+w/2,y+h*0.32,math,ha="center",va="center",fontsize=7.5,color=tc)
r=np.linspace(0,1,200)
wall=lambda r: 0.05+1.5*np.exp(-6*(r-0.2))
holey=lambda r: wall(r)*(1/(1+np.exp(-(r-0.26)/0.03)))
def frame(px,py,pw,ph):
    ax.plot([px,px,px+pw],[py+ph,py,py],color="#7F8C8D",lw=0.6)
def curve(px,py,pw,ph,f,**k):
    y=f(r); m=y<=1.0; ax.plot(px+pw*r[m],py+ph*y[m],**k)
C="#1F4E79"; R="#C0392B"
def sk_wall(px,py,pw,ph):
    rs=0.31; ax.add_patch(Rectangle((px+pw*rs,py),pw*(1-rs),ph,fc="#AED6F1",ec="none",alpha=0.6)); frame(px,py,pw,ph)
    curve(px,py,pw,ph,holey,color=C,lw=1.1); ax.plot(px+pw*0.2,py+ph*holey(np.array([0.2]))[0],"x",color=R,ms=4,mew=1.1)
def sk_quant(px,py,pw,ph):
    frame(px,py,pw,ph); curve(px,py,pw,ph,holey,color=C,lw=1.1); curve(px,py,pw,ph,lambda r:holey(r)+0.03*np.sin(40*r),color="#5DADE2",lw=0.9,ls=(0,(2,1.2)))
def sk_fix(px,py,pw,ph):
    frame(px,py,pw,ph); curve(px,py,pw,ph,holey,color="#AAB7B8",lw=0.9,ls=(0,(2,1.2))); curve(px,py,pw,ph,wall,color=C,lw=1.1)
def sk_two(px,py,pw,ph):
    frame(px,py,pw,ph); fa=wall; fb=lambda r: 0.05+0.75*np.exp(-3.2*(r-0.22))
    curve(px,py,pw,ph,fa,color=C,lw=1.0); curve(px,py,pw,ph,fb,color="#7D3C98",lw=1.0)
    m=(fa(r)<=1)&(fb(r)<=1); ax.fill_between(px+pw*r[m],py+ph*fa(r[m]),py+ph*fb(r[m]),color=R,alpha=0.3,lw=0)
g=np.linspace(-1,1,40); GX,GY=np.meshgrid(g,g); S=np.exp(-((GX-0.3)**2+(GY+0.2)**2)*1.5)+0.6*np.exp(-((GX+0.5)**2+(GY-0.4)**2)*3)
def surf(px,py,pw,ph,Z,cmap,box=True,vmax=None):
    s=min(pw,ph); cx=px+pw/2-s/2
    ax.imshow(Z,extent=(cx,cx+s,py,py+s),cmap=cmap,origin="lower",vmin=0,vmax=vmax or Z.max(),zorder=2,interpolation="bilinear")
    ax.add_patch(Rectangle((cx,py),s,s,fill=False,ec="#7F8C8D",lw=0.6,zorder=3))
    if box: ax.add_patch(Rectangle((cx+0.25*s,py+0.25*s),0.5*s,0.5*s,fill=False,ec=R,lw=0.8,ls=(0,(2,1.2)),zorder=4))
def sk_box(px,py,pw,ph): surf(px,py,pw,ph,S,"Greys",vmax=1.6)
def sk_dq(px,py,pw,ph): surf(px,py,pw,ph,np.abs(0.05*np.sin(9*GX)*np.cos(7*GY)),"Blues",vmax=0.3)
def sk_de(px,py,pw,ph):
    Z=0.25*np.exp(-((GX+0.75)**2+(GY+0.75)**2)*6)+np.abs(0.02*np.sin(9*GX)); surf(px,py,pw,ph,Z,"Blues",vmax=0.3)
cell(0,1,0,"Wall holds past r*",r"$\partial_r U \leq 0\ \ \forall r \geq r^*$","shown",sk_wall)
cell(1,2,0,"Wall survives",r"$r^*_Q = r^*$","shown",sk_quant)
cell(2,3,0,"Hole removed",r"$\partial_r U' \leq 0\ \ \forall r$","shown",sk_fix)
cell(3,4,0,"Bounded gap",r"$\max_r\, |U_A - U_B| \leq \varepsilon$","shown",sk_two)
cell(0,1,1,"No hole in a box",r"$E(x) \geq E_{\min}\ \ \forall x \in B$","shown",sk_box)
cell(1,2,1,"Small change",r"$|E_Q - E| \leq \varepsilon\ \ \forall x \in B$","shown",sk_dq)
cell(2,3,1,"Rest unchanged",r"$|E' - E| \leq \varepsilon\ \ \forall x \in B$","shown",sk_de)
cell(3,4,1,"Do they agree?",r"$|E_A - E_B| \leq \varepsilon\ \ \forall x \in B$","open")
cell(0,1,2,"Holds wherever\nthe system goes",r"$\forall x \in \mathrm{supp}\ p_T$","open")
cell(1,4,2,"Two models agree over the whole thermal ensemble",r"$|E_A - E_B| \leq \varepsilon\ \ \forall x \in \mathrm{supp}\ p_T$","open")
cell(0,4,3,"No hole anywhere: global statements about learned potentials",r"$\partial_r U \leq 0\ \ \forall x \in \mathbb{R}^{3N},\ r < r_0$","open")
cols=["One network","Near-identical\n(quantised)","Edited\n(fine-tuned)","Unrelated\n(retrained)"]
rows=["Path","Local\nenvironment","Thermal\nensemble","All\nconfigurations"]
for i,t in enumerate(cols): ax.text(x0+(i+.5)*cw,y0+nr*rh+0.06,t,ha="center",va="bottom",fontsize=8,linespacing=1.1)
for j,t in enumerate(rows): ax.text(x0-0.06,y0+(j+.5)*rh,t,ha="right",va="center",fontsize=8,linespacing=1.1)
px=0.66; A=dict(fc="#5D6D7E",ec="none"); B=dict(fc="#AEB6BF",ec="none")
yc=y0+0.5*rh; ax.add_patch(Circle((px-0.17,yc),0.07,**A)); ax.add_patch(Circle((px+0.17,yc),0.07,**B))
ax.annotate("",xy=(px+0.02,yc+0.15),xytext=(px+0.24,yc+0.15),arrowprops=dict(arrowstyle="-|>",color=R,lw=0.9,mutation_scale=7))
yc=y0+1.5*rh
for ang in (90,210,330):
    t=np.deg2rad(ang); q=(px+0.22*np.cos(t),yc+0.22*np.sin(t))
    ax.plot([px,q[0]],[yc,q[1]],color="#AEB6BF",lw=0.8,zorder=1); ax.add_patch(Circle(q,0.05,**B,zorder=2))
    ax.add_patch(Rectangle((q[0]-0.085,q[1]-0.085),0.17,0.17,fill=False,ec=R,lw=0.6,ls=(0,(2,1.5)),zorder=3))
ax.add_patch(Circle((px,yc),0.065,**A,zorder=2))
yc=y0+2.5*rh
for c in np.array([[-0.2,0.17],[0.08,0.22],[0.24,0.02],[-0.06,-0.04],[-0.24,-0.2],[0.14,-0.22]])+[px,yc]:
    a=np.random.default_rng(int(1e3*c[0])).uniform(0,2*np.pi)
    for s in (-1,1):
        h=c+0.085*np.array([np.cos(a+s*0.91),np.sin(a+s*0.91)]); ax.plot([c[0],h[0]],[c[1],h[1]],color="#AEB6BF",lw=0.7)
        ax.add_patch(Circle(h,0.028,fc="#D5D8DC",ec="none"))
    ax.add_patch(Circle(c,0.045,fc=R,ec="none"))
yc=y0+3.5*rh
ax.add_patch(FancyBboxPatch((px-0.28,yc-0.27),0.56,0.54,boxstyle="round,pad=0,rounding_size=0.05",fc="#F4F6F6",ec="#AEB6BF",lw=0.7))
pts=np.random.default_rng(3).uniform([px-0.25,yc-0.24],[px+0.25,yc+0.24],(60,2)); ax.scatter(pts[:,0],pts[:,1],s=0.8,c="#5D6D7E",lw=0)
ax.annotate("",xy=(x0+nc*cw,y0-0.12),xytext=(x0+0.05,y0-0.12),arrowprops=dict(arrowstyle="-|>",color="#555",lw=1))
ax.text(x0+nc*cw/2,y0-0.30,"Networks less alike  →  harder to certify",ha="center",fontsize=8,color="#333")
ax.annotate("",xy=(0.26,y0+nr*rh),xytext=(0.26,y0+0.05),arrowprops=dict(arrowstyle="-|>",color="#555",lw=1))
ax.text(0.12,y0+nr*rh/2,"More general domain  →  harder to certify",rotation=90,ha="center",va="center",fontsize=8,color="#333")
ly=0.08
for (lab,st),lx in zip([("shown in this work","shown"),("open","open")],[x0+1.30,x0+3.40]):
    fc,ec,ls=ST[st]; ax.add_patch(FancyBboxPatch((lx,ly),0.22,0.14,boxstyle="round,pad=0,rounding_size=0.03",fc=fc,ec=ec,lw=0.8,ls=ls))
    ax.text(lx+0.28,ly+0.07,lab,va="center",fontsize=7.5)
ax.set_xlim(0,W); ax.set_ylim(0,H)
fig.savefig("verification_landscape.png")
plt.rcParams["svg.fonttype"]="none"
fig.savefig("verification_landscape.svg")
print({k:v for k,v in render_check(fig,bbox_inches="standard",final_width_in=7.2,min_pt=7).items() if v} or "nothing found"); plt.close(fig)
from PIL import Image
im=Image.open("verification_landscape.png"); im.crop((700,1200,2880,1780)).save(os.environ["CS_WORKDIR"]+"/.cache/crop_path.png")
