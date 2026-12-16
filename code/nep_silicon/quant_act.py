"""int8 weight + activation quantisation of the silicon NEP (W8A8), certified by decomposition.

Quantised model (static per-tensor symmetric activation scales, calibrated on thermal cells):
  x  = q_scaler * q                         (layer-0 input)          -> xq = s_x round(x / s_x), clipped to +-127 s_x
  zq = W0q xq - b0                          (int32 accumulate, exact)
  h  = tanh(zq)                             -> hq = round(127 h) / 127 (s_h = 1/127, fixed by the tanh range)
  E  = w1q . hq - b_global
Rounding is deterministic, but bound propagation cannot relax round() usefully, so each rounding error is treated
as an unknown bounded perturbation (sound): |xq - x| <= s_x/2 per component (valid only where x stays inside the
calibrated range, checked with CROWN bounds on x over the box), |hq - h| <= 1/254.
Then, with Q_w the weight-only int8 model (certified separately by the difference graph),
  |[Q(u) - Q(0)] - [T(u) - T(0)]| <= eps_w + sum_i |w1q_i| (L_i eta_i + 1/254) + |Q(0) - Q_w(0)|,
  eta_i = (s_x/2) sum_j |W0q_ij|,  L_i = sup sech^2 over the CROWN bounds of z_i on the box (<= 1).
"""
import torch, torch.nn as nn


def fake_quant_energy(S, l0, l1, qs, s_x, u):
    """Exact (simulated) W8A8 site energy for displacements u, using NEPSite S's descriptors. l0 holds W0q*qs."""
    q = S.descriptors(u); x = q * qs
    xq = torch.clamp(torch.round(x / s_x), -127, 127) * s_x
    W0q = l0.weight / qs.view(1, -1)
    z = xq @ W0q.T + l0.bias
    hq = torch.round(torch.tanh(z) * 127) / 127
    return hq @ l1.weight.T + l1.bias


class ScaledDesc(nn.Module):
    def __init__(self, S, qs): super().__init__(); self.S = S; self.register_buffer("qs", qs.view(1, -1))
    def forward(self, u): return self.S.descriptors(u) * self.qs


class PreAct(nn.Module):
    def __init__(self, S, l0): super().__init__(); self.S = S; self.l0 = l0
    def forward(self, u): return self.l0(self.S.descriptors(u))
