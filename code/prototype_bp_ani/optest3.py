import torch, torch.nn as nn, warnings, math; warnings.filterwarnings("ignore")
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm
class M(nn.Module):
    def __init__(s,f): super().__init__(); s.f=f
    def forward(s,x): return s.f(x)
tests={"gelu":lambda x: nn.functional.gelu(3*x-4.5),
"erf":lambda x: torch.erf(3*x-4.5),
"gelu_deriv":lambda x: 0.5*(1+torch.erf((3*x-4.5)/math.sqrt(2)))+(3*x-4.5)*torch.exp(-(3*x-4.5)**2/2)/math.sqrt(2*math.pi),
"smoothcut":lambda x: torch.exp(1-1/(1-(x/5.2)**2)),
"pow1.5":lambda x: torch.exp(1.5*torch.log(x*1.8897))}
x0=torch.tensor([[1.5]])
for meth in ["CROWN-IBP"]:
  for k,f in tests.items():
    try:
        m=BoundedModule(M(f),x0,verbose=False)
        xb=BoundedTensor(x0,PerturbationLpNorm(norm=float('inf'),x_L=torch.tensor([[1.4]]),x_U=torch.tensor([[1.6]])))
        lb,ub=m.compute_bounds(x=(xb,),method=meth)
        g=torch.linspace(1.4,1.6,2001).unsqueeze(1); v=f(g)
        print(f"{k:11s} [{lb.item():.4f},{ub.item():.4f}] true [{v.min():.4f},{v.max():.4f}] sound={bool(lb<=v.min()+1e-5 and ub>=v.max()-1e-5)}")
    except Exception as e: print(k,"FAIL",type(e).__name__,str(e)[:150])
