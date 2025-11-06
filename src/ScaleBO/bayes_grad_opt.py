# hybrid_framework.py
import torch
from typing import Tuple, Callable, Optional

from ScaleBO.bayes_opt import BayesOpt

Tensor = torch.Tensor

def project_to_box(x: Tensor, bounds: Tensor) -> Tensor:
    return torch.max(torch.min(x, bounds[1]), bounds[0])

def gradient_local_optimize(
    x0: Tensor,
    objective: Callable[[Tensor], Tensor],
    bounds: Tensor,
    steps: int = 5,
    lr: float = 1e-2,
    device: Optional[torch.device] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Simple projected gradient descent from x0 for `steps`.
    Returns:
        x_best: (1, d) best point found in this local run
        y_best: (1,)   best value
        X_path: (steps, d) all evaluated points along GD path
        Y_path: (steps, 1) objective values along GD path
    """
    device = device or x0.device
    x = x0.clone().detach().to(device).requires_grad_(True)
    opt = torch.optim.SGD([x], lr=lr)

    Xs, Ys = [], []
    x_best, y_best = None, None

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        y = objective(x)            # shape: (1,) or (1,1)
        y.sum().backward()
        opt.step()
        with torch.no_grad():
            x[:] = project_to_box(x, bounds)
            y_detach = y.detach()
            if y_detach.ndim == 0:
                y_detach = y_detach.view(1, 1)
            elif y_detach.ndim == 1:
                y_detach = y_detach.view(-1, 1)

            Xs.append(x.detach().clone().view(1, -1))
            Ys.append(y_detach.view(1, 1))

            if (y_best is None) or (y_detach.item() < y_best.item()):
                x_best = x.detach().clone().view(1, -1)
                y_best = y_detach.clone().view(1, 1)

    X_path = torch.cat(Xs, dim=0) if Xs else x0.clone().view(1, -1)
    Y_path = torch.cat(Ys, dim=0) if Ys else objective(x0).view(1, 1)
    return x_best, y_best, X_path, Y_path


class HybridOpt:
    """
    Hybrid optimizer that *adapts to your BayesGradOpt style*.

    It expects a `bo` backend with:
      - bo.bounds : (2, d) Tensor
      - bo.objective(x): Callable returning f(x)
      - bo.suggest(n_suggestions, noise_level, acq_type, maximize, model) -> (q, d)
      - bo.observe(new_X, new_Y)
      - bo.train_X, bo.train_Y tracked internally (your class already does this)
      - bo.best maintained internally (your class already does this)
    """
    def __init__(
        self,
        bo_backend,                       # your BayesGradOpt instance
        x_start: Optional[Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        self.bo = bo_backend
        self.bounds = bo_backend.bounds
        self.objective = bo_backend.objective
        self.device = device or getattr(bo_backend, "device", torch.device("cpu"))

        # pick start: user-provided or current incumbent
        if x_start is not None:
            self.x_curr = x_start.clone().detach().to(self.device).view(1, -1)
        else:
            # use your current best (x*, y*)
            self.x_curr = bo_backend.best[0].clone().detach().to(self.device).view(1, -1)

        # logs (optional)
        self.history_x = [self.x_curr.clone()]
        with torch.no_grad():
            y0 = self.objective(self.x_curr)
            y0 = y0.view(1, 1) if y0.ndim <= 1 else y0
        self.history_y = [y0.clone()]

    @torch.no_grad()
    def _pick_better(self,
                     cand_a: Tuple[Tensor, Tensor],
                     cand_b: Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor, str]:
        xa, ya = cand_a
        xb, yb = cand_b
        if ya.item() <= yb.item():
            return xa, ya, "Grad"
        else:
            return xb, yb, "BO"

    def cycle(
        self,
        grad_steps: int = 5,
        grad_lr: float = 1e-2,
        bo_points: int = 1,
        *,
        noise_level: float = 1e-6,
        acq_type: str = "ucb",
        model: str = "GP",
        maximize: bool = False,
        verbose: bool = True,
    ):
        """
        One hybrid cycle:
          1) local GD from current x
          2) BO propose q points, evaluate
          3) pick better of (best GD) vs (best BO candidate)
          4) add *all* newly evaluated points to BO (keeps your dataset complete)
        """
        All_X = self.bo.train_X
        All_Y = self.bo.train_Y
        # (1) Gradient local improve from current
        xg_best, yg_best, Xg_all, Yg_all = gradient_local_optimize(
            self.x_curr,
            self.objective,
            self.bounds,
            steps=grad_steps,
            lr=grad_lr,
            device=self.device
        )
        # add all x and y
        All_X = torch.cat([All_X, Xg_all], dim=0)
        All_Y = torch.cat([All_Y, Yg_all], dim=0)

        # print(f"[Gradient Path] {Xg_all.shape[0]} points evaluated.")
        # (2) BO proposals (forward your style & args)
        # initialize BO suggestions from your current x_curr
        X_bos = []
        Y_bos = []
        for _ in range(bo_points):
            X_bo = self.bo.suggest(
                n_suggestions=1,
                noise_level=noise_level,
                acq_type=acq_type,
                model=model,
                maximize=maximize,
            )
            Y_bo = self.objective(X_bo)
            X_bos.append(X_bo)
            Y_bos.append(Y_bo)
        X_bo = torch.cat(X_bos, dim=0)
        Y_bo = torch.cat(Y_bos, dim=0)
        # add all x and y
        All_X = torch.cat([All_X, X_bo], dim=0)
        All_Y = torch.cat([All_Y, Y_bo], dim=0)
        # (3) compare best-in-cycle
        idx = torch.argmin(Y_bo.view(-1))
        x_bo_best = X_bo[idx:idx+1]
        y_bo_best = Y_bo[idx:idx+1]
        x_next, y_next, picked = self._pick_better((xg_best, yg_best),
                                                   (x_bo_best, y_bo_best))

        # (4) add *all* new points to your BO dataset (so your GP/BNN sees everything)
        # self.bo.observe(xg_best, yg_best)     # GD path points
        self.bo.observe(X_bo, Y_bo)         # BO batch

        # update current
        self.x_curr = x_next.detach()
        if verbose:
            global_best = All_Y.min().item()
            print(f"[Hybrid] picked={picked:>4s}  y={y_next.item():.6f}  (global_best={global_best:.6f})")

        self.history_x.append(self.x_curr.clone())
        self.history_y.append(y_next.clone())
        self.all_evaluated_X = All_X
        self.all_evaluated_Y = All_Y

        return x_next, y_next, picked

    def run(
        self,
        n_cycles: int = 10,
        grad_steps_per_cycle: int = 5,
        grad_lr: float = 1e-2,
        bo_points_per_cycle: int = 1,
        noise_level: float = 1e-6,
        acq_type: str = "ucb",
        model: str = "GP",
        maximize: bool = False,
        verbose: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """
        Execute multiple hybrid cycles. Returns best (x, y) at the end,
        while your BO backend keeps a full record in bo.train_X / bo.train_Y / bo.best.
        """
        # ensure current start is recorded (optional, but keeps logs tidy)
        if verbose:
            with torch.no_grad():
                y_start = self.objective(self.x_curr).item()
            print(f"[Hybrid Init] y={y_start:.6f} at x={self.x_curr.cpu().numpy()}")

        for _ in range(n_cycles):
            self.cycle(
                grad_steps=grad_steps_per_cycle,
                grad_lr=grad_lr,
                bo_points=bo_points_per_cycle,
                noise_level=noise_level,
                acq_type=acq_type,
                model=model,
                maximize=maximize,
                verbose=verbose,
            )

        # best from your BO dataset
        best_idx = torch.argmin(self.bo.train_Y.view(-1))
        x_best = self.bo.train_X[best_idx:best_idx+1]
        y_best = self.bo.train_Y[best_idx:best_idx+1]
        return x_best, y_best


# test the hybrid optimizer
if __name__ == "__main__":

    torch.set_default_dtype(torch.double)

    # Example objective (replace with yours)
    def rastrigin(x: torch.Tensor) -> torch.Tensor:
        A = 10.0
        d = x.shape[-1]
        return A * d + torch.sum(x ** 2 - A * torch.cos(2 * torch.pi * x), dim=-1, keepdim=True)

    import pandas as pd
    from datetime import datetime

    N_RUNS = 5
    seed_base = 1
    records = []

    for r in range(1, N_RUNS + 1):
        torch.manual_seed(seed_base + r)

        d = 5
        bounds = torch.tensor([[-5.12]*d, [5.12]*d], dtype=torch.double)

        bo = BayesOpt(bounds=bounds,
                    num_initial_points=5,
                    objective=rastrigin,
                    initial_sampling="sobol")

        x0 = bo.train_X[torch.argmin(bo.train_Y)].view(1, -1)
        hybrid = HybridOpt(bo_backend=bo, x_start=x0)

        x_best, y_best = hybrid.run(
            n_cycles=200,
            grad_steps_per_cycle=1,
            grad_lr=0.01,
            bo_points_per_cycle=1,
            noise_level=1e-6,
            acq_type="log_ei",   # "ucb" | "ei" | "log_ei" | "pi"
            model="GP",      # "GP"  | "BNN"
            maximize=False,
            verbose=True,
        )

        records.append({"trial": r, "best_y": float(y_best.item())})

    # Save to CSV
    df = pd.DataFrame(records).sort_values("trial")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = f"hybrid_best_y_{stamp}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} runs to: {out_csv}\n", df)