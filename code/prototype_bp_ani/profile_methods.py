import torch,warnings,time,resource;warnings.filterwarnings('ignore')
from ani_dimer import ANIDimer
from certify import Certifier
D=ANIDimer('H','H',deriv=True)
L=torch.linspace(0.40,0.70,33)[:-1].view(-1,1); H=L+0.3/32
with torch.no_grad(): true=torch.stack([D(torch.linspace(a.item(),b.item(),200).view(-1,1)).max() for a,b in zip(L,H)])
for meth in ['IBP','CROWN-IBP']:
    c=Certifier(D,1,meth); t=time.time(); lb,ub=c.bounds(L,H)
    print(meth, f'{time.time()-t:.2f}s for 32 boxes  mem {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f}GB  median ub-true {float((ub-true).median()):.3f}  sound {bool((ub>=true-1e-4).all())}')
