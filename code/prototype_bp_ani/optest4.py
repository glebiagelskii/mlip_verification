import torch, torch.nn as nn, warnings, math; warnings.filterwarnings("ignore")
import erf_bound
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm
class M(nn.Module):
    def __init__(s,f): super().__init__(); s.f=f
    def forward(s,x): return s.f(x)
S2=math.sqrt(2); S2P=math.sqrt(2*math.pi)
tests={"erf":lambda x: torch.erf(x),
"gelu":lambda x: 0.5*x*(1+torch.erf(x/S2)),
"gelu_deriv":lambda x: 0.5*(1+torch.erf(x/S2))+x*torch.exp(-x*x/2)/S2P}
torch.manual_seed(0); bad=0; n=0; worst={}
for k,f in tests.items():
    m=BoundedModule(M(f),torch.zeros(1,1),verbose=False)
    for meth in ["CROWN-IBP","CROWN"]:
        for trial in range(300):
            a=(torch.rand(1)*12-6).item(); w=(10**(-torch.rand(1)*4)).item()*3
            L=torch.tensor([[a]]);H=L+w
            xb=BoundedTensor(L,PerturbationLpNorm(norm=float('inf'),x_L=L,x_U=H))
            lb,ub=m.compute_bounds(x=(xb,),method=meth)
            v=f(torch.linspace(a,a+w,2001).view(-1,1))
            n+=1
            if lb.item()>v.min().item()+1e-6 or ub.item()<v.max().item()-1e-6: bad+=1; print("UNSOUND",k,meth,a,w,lb.item(),ub.item(),v.min().item(),v.max().item())
            worst[(k,meth)]=max(worst.get((k,meth),0),(ub-lb).item()-(v.max()-v.min()).item())
print(f"{n} random boxes, unsound: {bad}")
for kk,vv in worst.items(): print(kk, f"max slack {vv:.3f}")
