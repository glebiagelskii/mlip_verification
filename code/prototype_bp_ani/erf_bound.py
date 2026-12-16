"""Sound auto_LiRPA bounds for erf, registered for the 'onnx::Erf' node.

erf is odd, strictly increasing and S-shaped with a single inflection point at 0
(convex for x < 0, concave for x > 0), exactly like tanh and arctan. auto_LiRPA's
BoundAtan is implemented as a subclass of the generic S-shaped BoundTanh machinery with
its own (f, f') pair and the inverse of f' on d >= 0; erf is added the same way.
This lets GELU(x) = 0.5 x (1 + erf(x/sqrt 2)) and its derivative be bounded.
"""
import math, torch
from auto_LiRPA import register_custom_op
from auto_LiRPA.operators.s_shaped import BoundTanh

_C = 2.0 / math.sqrt(math.pi)


def derf(x):
    return _C * torch.exp(-x * x)


class BoundErf(BoundTanh):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options, activation=("erf", torch.erf, derf))
        self.split_range = (-torch.inf, torch.inf)

    def _same_slope_tangent_point(self, k):
        # invert erf'(d) = (2/sqrt(pi)) exp(-d^2) = k on d >= 0
        k = k.clamp(min=torch.finfo(k.dtype).tiny, max=_C)
        return torch.sqrt(torch.clamp(-torch.log(k / _C), min=0.0))

    def forward(self, x):
        return torch.erf(x)

    def build_gradient_node(self, grad_upstream):
        raise NotImplementedError


register_custom_op("onnx::Erf", BoundErf)
