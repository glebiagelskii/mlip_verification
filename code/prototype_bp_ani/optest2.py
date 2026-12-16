import torch, torch.nn as nn, warnings; warnings.filterwarnings("ignore")
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm
class M(nn.Module):
    def __init__(s,f): super().__init__(); s.f=f
    def forward(s,x): return s.f(x)
tests={"log":lambda x: torch.log(x+0.5),"div":lambda x: (x*x+1)/(x+2.0),"recip":lambda x: 1.0/(x+1.0),
"pow_via_explog":lambda x: torch.exp(14.1*torch.log(torch.relu(0.4*x-0.1)+0.1)),
"guarded_sqrt":lambda x: torch.sqrt(torch.relu(1-0.9025*(x-1.5)**2-0.09)+0.09)}
x0=torch.tensor([[1.5]])
for meth in ["CROWN-IBP","IBP"]:
  for k,f in tests.items():
    try:
        m=BoundedModule(M(f),x0,verbose=False)
        xb=BoundedTensor(x0,PerturbationLpNorm(norm=float('inf'),x_L=torch.tensor([[1.4]]),x_U=torch.tensor([[1.6]])))
        lb,ub=m.compute_bounds(x=(xb,),method=meth)
        g=torch.linspace(1.4,1.6,2001).unsqueeze(1); v=f(g)
        print(f"{meth:9s} {k:15s} [{lb.item():.4f},{ub.item():.4f}] true [{v.min():.4f},{v.max():.4f}] sound={bool(lb<=v.min()+1e-5 and ub>=v.max()-1e-5)}")
    except Exception as e: print(meth,k,"FAIL",type(e).__name__,str(e)[:100])
