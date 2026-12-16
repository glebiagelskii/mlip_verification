"""Certifiability vs accuracy: retrain teacher (on SW) and student (on teacher) with path-norm penalty lam,
then measure test error and certified bounds on the 12-D, delta = 0.02 A domain. Writes crystal_lam.json and
crystal_lam_models.pt (one teacher/student pair per lam)."""
import json, time, torch
from crystal import SW, BPAtom, NNB, Delta, retarget
from crystal_train import make_data, train, path_norm, sample
from crystal_grad import GradDelta, path_bound
from certify import Certifier

LAMS = [0.0, 1e-8, 1e-7, 1e-6, 1e-5]
ND, DELTA = 4, 0.02


def nd_view(m, nd):
    if isinstance(m, SW): return SW(nd)
    v = BPAtom(nd, m.net[0].out_features, m.fmu, m.fsd); v.load_state_dict(m.state_dict())
    for p in v.parameters(): p.requires_grad_(False)
    return v.eval()


def evaluate(models, nd=ND, delta=DELTA, seed=1):
    dim = 3 * nd; g = torch.Generator().manual_seed(seed)
    pts = torch.cat([(torch.rand(20000, dim, generator=g) * 2 - 1) * delta,
                     torch.where(torch.rand(4096, dim, generator=g) < 0.5, -delta, delta)])
    out = {}
    for a, b in [("student", "teacher"), ("teacher", "ref"), ("student", "ref")]:
        A, B = nd_view(models[a], nd), nd_view(models[b], nd)
        D = Delta(A, B).eval()
        with torch.no_grad(): lower = float(D(pts).abs().max())
        lb, ub = Certifier(D, dim, "CROWN").bounds(torch.full((1, dim), -delta), torch.full((1, dim), delta))
        e1 = float(torch.maximum(ub.abs(), lb.abs()))
        t0 = time.time(); ep, _ = path_bound(Certifier(GradDelta(A, B).eval(), dim, "CROWN"), delta, dim, K=8)
        out[f"{a} vs {b}"] = dict(true_max_lb_meV=1e3 * lower, energy_one_box_meV=1e3 * e1, force_path_meV=1e3 * ep,
                                  ratio_force=ep / lower, seconds=round(time.time() - t0, 1))
    return out


def main():
    ref, X, Y, fmu, fsd = make_data(0)
    g = torch.Generator().manual_seed(7); Xte = sample(20000, g)
    with torch.no_grad(): yr = ref(Xte)
    res, saved = [], {}
    for lam in LAMS:
        t0 = time.time()
        teacher = train(BPAtom(NNB, 64, fmu, fsd), X, Y, lam=lam)
        Xs = sample(60000, torch.Generator().manual_seed(3))
        with torch.no_grad(): Ys = teacher(Xs)
        student = train(BPAtom(NNB, 16, fmu, fsd), Xs, Ys, lam=lam)
        with torch.no_grad(): yt, ys = teacher(Xte), student(Xte)
        rm = lambda a, b: 1e3 * float(((a - b) ** 2).mean().sqrt())
        row = dict(lam=lam, train_s=round(time.time() - t0),
                   rmse_teacher_ref_meV=rm(yt, yr), rmse_student_teacher_meV=rm(ys, yt), rmse_student_ref_meV=rm(ys, yr),
                   pathnorm_teacher=float(path_norm(teacher)), pathnorm_student=float(path_norm(student)))
        row["cert"] = evaluate({"ref": ref, "teacher": teacher, "student": student})
        res.append(row); saved[str(lam)] = {"teacher": teacher.state_dict(), "student": student.state_dict()}
        print(json.dumps(row), flush=True)
        json.dump(res, open("crystal_lam.json", "w"), indent=1)
        torch.save({"fmu": fmu, "fsd": fsd, "models": saved}, "/home/claude/crown_mlip/crystal_lam_models.pt")
    return res


if __name__ == "__main__": main()
