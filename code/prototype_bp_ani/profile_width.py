import torch,warnings,time;warnings.filterwarnings('ignore')
from ani_dimer import ANIDimer
from certify import Certifier
D=ANIDimer('H','H',deriv=True)
for meth in ['IBP','CROWN-IBP','CROWN']:
    c=Certifier(D,1,meth)
    for w in [1e-2,1e-3,1e-4]:
        L=torch.full((8,1),0.55)+torch.arange(8).view(-1,1)*0.01; H=L+w
        with torch.no_grad(): true=torch.stack([D(torch.linspace(a.item(),b.item(),50).view(-1,1)).max() for a,b in zip(L,H)])
        t=time.time(); lb,ub=c.bounds(L,H); dt=time.time()-t
        print(f'{meth:9s} w={w:.0e}  slack median {float((ub-true).median()):9.3f} eV/A   {dt/8*1e3:7.1f} ms/box')
        if meth=='CROWN' and w==1e-3: break
