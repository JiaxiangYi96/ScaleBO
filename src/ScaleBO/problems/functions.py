# ------------------ Beginning of Reference Python Module ---------------------
""" Module for common benchmark functions for black-box optimization. the test
functions are design to be maximized, since the qEI and qPI acquisition
functions are defined for maximization.If you want to minimize them, simply
negate the output.
"""
#
#                                                                       Modules
# =============================================================================
# import Variable

import torch
from typing import Callable, Dict, Tuple

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'J.Yi@tudelft.nl'
__credits__ = ['Jiaxiang Yi']
__status__ = 'Stable'
# =============================================================================



def sphere(x: torch.Tensor) -> torch.Tensor:                  # ~[-5.12, 5.12]^d
    return -torch.sum(x**2, dim=-1).reshape(-1, 1)

def rastrigin(x: torch.Tensor) -> torch.Tensor:               # ~[-5.12, 5.12]^d
    A = 10.0
    d = x.shape[-1]
    obj = A*d + torch.sum(x**2 - A*torch.cos(2*torch.pi*x), dim=-1)
    return -obj.reshape(-1, 1)

def rosenbrock(x: torch.Tensor) -> torch.Tensor:              # ~[-2, 2]^d
    x1, x2 = x[..., :-1], x[..., 1:]
    return -torch.sum(100.0*(x2 - x1**2)**2 + (1.0 - x1)**2, dim=-1).reshape(-1, 1)

def ackley(x: torch.Tensor) -> torch.Tensor:                  # ~[-32.768, 32.768]^d
    # d = x.shape[-1]
    s1 = torch.mean(x**2, dim=-1)
    s2 = torch.mean(torch.cos(2*torch.pi*x), dim=-1)
    obj = 20.0 - 20.0*torch.exp(-0.2*torch.sqrt(s1 + 1e-12)) - torch.exp(s2) + torch.e
    return -obj.reshape(-1, 1)


def griewank(x: torch.Tensor) -> torch.Tensor:                # ~[-600, 600]^d
    i = torch.arange(1, x.shape[-1]+1, device=x.device, dtype=x.dtype)
    obj = torch.sum(x**2, dim=-1)/4000.0 - torch.prod(torch.cos(x/torch.sqrt(i)), dim=-1) + 1.0
    return -obj.reshape(-1, 1)

def schwefel(x: torch.Tensor) -> torch.Tensor:                # ~[-500, 500]^d
    d = x.shape[-1]
    obj = 418.9829*d - torch.sum(x*torch.sin(torch.sqrt(torch.clamp(x.abs(), min=1e-12))), dim=-1)
    return -obj.reshape(-1, 1)

def levy(x: torch.Tensor) -> torch.Tensor:                    # ~[-10, 10]^d
    w = 1 + (x - 1)/4
    term1 = torch.sin(torch.pi*w[..., 0])**2
    wi = w[..., :-1]
    term2 = torch.sum((wi-1)**2 * (1 + 10*torch.sin(torch.pi*wi + 1)**2), dim=-1)
    term3 = (w[..., -1]-1)**2 * (1 + torch.sin(2*torch.pi*w[..., -1])**2)
    obj = term1 + term2 + term3
    return -obj.reshape(-1, 1)

def zakharov(x: torch.Tensor) -> torch.Tensor:                # ~[-5, 10]^d
    i = torch.arange(1, x.shape[-1]+1, device=x.device, dtype=x.dtype)
    s1 = torch.sum(x, dim=-1)
    s2 = torch.sum(i*x, dim=-1)
    obj = s1**2 + s2**2 + torch.sum(x**2, dim=-1)
    return -obj.reshape(-1, 1)

def styblinski_tang(x: torch.Tensor) -> torch.Tensor:         # ~[-5, 5]^d
    return -0.5*torch.sum(x**4 - 16*x**3 + 5*x**2, dim=-1).reshape(-1, 1)

# ---------- registry and bounds ----------
FUNS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "sphere": sphere, "rastrigin": rastrigin, "rosenbrock": rosenbrock,
    "ackley": ackley, "griewank": griewank, "schwefel": schwefel,
    "levy": levy, "zakharov": zakharov, "styblinski_tang": styblinski_tang,
}

BOUNDS: Dict[str, Tuple[float, float]] = {
    "sphere": (-5.12, 5.12),
    "rastrigin": (-5.12, 5.12),
    "rosenbrock": (-2.0, 2.0),
    "ackley": (-32.768, 32.768),
    "griewank": (-600.0, 600.0),
    "schwefel": (-500.0, 500.0),
    "levy": (-10.0, 10.0),
    "zakharov": (-5.0, 10.0),
    "styblinski_tang": (-5.0, 5.0),
}

def get_function(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    if name not in FUNS:
        raise ValueError(f"Unknown function '{name}'. Choose from {list(FUNS.keys())}")
    return FUNS[name]

def get_bounds(name: str, dim: int, device=None, dtype=torch.float64) -> Tuple[torch.Tensor, torch.Tensor]:
    if name not in BOUNDS:
        raise ValueError(f"Unknown function '{name}'. Choose from {list(BOUNDS.keys())}")
    lo, hi = BOUNDS[name]
    # create bounds tensors
    lb = torch.full((dim,), lo, device=device, dtype=dtype)
    ub = torch.full((dim,), hi, device=device, dtype=dtype)
    bounds = torch.stack([lb, ub], dim=0)  # shape: (2, d)
    return bounds
