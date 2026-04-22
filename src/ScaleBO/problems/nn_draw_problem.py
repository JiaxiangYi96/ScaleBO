
# ------------------ Beginning of Reference Python Module ---------------------
""" Module for nn_draw_problem, a synthetic black-box optimization problem
where the objective is a fixed random MLP. The MLP weights are sampled once
and can be saved/loaded from disk to ensure reproducibility across runs.

Classes
-------
DrawnMLP
    The MLP architecture for the neural network drawn problem.

Functions
---------
nn_drawn
    Builds a fixed random MLP and returns a callable objective function.

References
----------
Li, Y. L., Rudner, T. G., & Wilson, A. G. (2023). A study of bayesian neural
network surrogates for bayesian optimization. arXiv preprint arXiv:2305.20028.

"""
#
#                                                                       Modules
# =============================================================================
from pathlib import Path
from typing import Callable, Optional, Union

import torch
import torch.nn as nn

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'J.Yi@tudelft.nl'
__credits__ = ['Jiaxiang Yi']
__status__ = 'Stable'
# =============================================================================


PROBLEMS_DIR = Path(__file__).resolve().parent



def _resolve_problem_path(path: Union[str, Path]) -> Path:
    """get the path of sampled weights of the neural network.

    Parameters
    ----------
    path : Union[str, Path]
        path of the weights

    Returns
    -------
    Path
        the absolute weight path.
    """

    path = Path(path)
    if path.is_absolute():
        return path
    return PROBLEMS_DIR / path


class DrawnMLP(nn.Module):
    """
    A forward multilayer perceptron with 2 hidden layers and a single output.
    Fixed MLP objective:

        input_dim -> 256 -> 256 -> output_dim

    with tanh activations between hidden layers.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 1,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected input dimension {self.input_dim}, got {x.shape[-1]}."
            )
        return self.net(x)

def nn_drawn(
    input_dim: int,
    hidden_dim: int = 256,
    output_dim: int = 1,
    seed: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
    weight_path: Optional[Union[str, Path]] = None,
    resume: bool = False,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Build one fixed random MLP and return a callable objective.

    Behavior
    --------
    - if resume=True: load weights from disk
    - else: sample new weights and optionally save them
    - returned function can be called many times without re-loading weights
    """

    model = DrawnMLP(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
    ).to(device=device, dtype=dtype)

    if resume:
        if weight_path is None:
            raise ValueError("weight_path must be provided when resume=True.")

        weight_path = _resolve_problem_path(weight_path)
        if not weight_path.exists():
            raise FileNotFoundError(f"Weight file not found: {weight_path}")

        state_dict = torch.load(weight_path, map_location=device, weights_only=False)
        model.load_state_dict(state_dict)

    else:
        if seed is None:
            raise ValueError("seed must be provided when resume=False.")

        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

        with torch.no_grad():
            for param in model.parameters():
                sampled = torch.randn(
                    param.shape,
                    generator=generator,
                    device=param.device,
                    dtype=param.dtype,
                )
                param.copy_(sampled)

        if weight_path is None:
            weight_path = PROBLEMS_DIR / f"nn_drawn_{seed}.pt"
        else:
            weight_path = _resolve_problem_path(weight_path)

        weight_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weight_path)

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    param = next(model.parameters())

    def objective(x: torch.Tensor) -> torch.Tensor:
        x_tensor = torch.as_tensor(x, device=param.device, dtype=param.dtype)
        with torch.no_grad():
            return model(x_tensor)

    objective.model = model
    objective.weight_path = weight_path
    # bounds of the input space are [0, 1]^input_dim since we use randn to sample the weights
    lb = torch.full((input_dim,), 0, device=device, dtype=dtype)
    ub = torch.full((input_dim,), 1, device=device, dtype=dtype)
    objective.bounds = torch.stack([lb, ub], dim=0)  # shape: (2, d)

    objective.metadata = {
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "output_dim": output_dim,
        "seed": seed,
        "resume": resume,
    }

    return objective



