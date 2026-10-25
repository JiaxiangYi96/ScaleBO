# ScaleBO
A repo for implementing Bayesian optimization at scale

## Variance estimation Gaussian process (VeGP)

`SingleTaskVeGP` uses the VeBNN three-stage training structure with GP mean
models: fit a homoscedastic GP, train a `GammaVarNet` on its squared residuals,
then fit a GP with the estimated noise variance on the training covariance
diagonal (`SingleTaskGP(train_Yvar=...)`). It requires BoTorch, GPyTorch and
the external VeBNN package, like the existing VeBNN model.

```python
from ScaleBO.models.vegp import SingleTaskVeGP

# X: floating-point tensor (n, d); Y: same dtype, shape (n, 1).
model = SingleTaskVeGP(X, Y, device=X.device)
model.fit(
    init_config={"maxiter": 100},
    var_config={"num_epochs": 1000, "batch_size": 64, "lr": 1e-2},
    gp_config={"maxiter": 100},
)
mean, epistemic_std = model.epistemic_distribution(X_test)
aleatoric_std = model.aleatoric_std(X_test)
latent_posterior = model.posterior(X_test)
observation_posterior = model.posterior(X_test, observation_noise=True)
```

Predictions use original target units. `posterior()` excludes observation noise
by default; `observation_noise=True` adds the variance network's prediction at
the query points. `aleatoric_std()` retains input gradients and can be used with
the existing `VeBNNUCB` acquisition. Input/target transforms and the variance
network can be supplied to the constructor. This model currently supports one
output, performs one variance/mean refinement pass, and fits exact GPs.

For batch risk-averse BO, `VeGPBayesOpt` follows the `VeBNNBayesOpt` interface:

```python
from ScaleBO.opts.vegp_rahbo import VeGPBayesOpt
from ScaleBO.problems.noisy_functions import HeteroSine

problem = HeteroSine()
bo = VeGPBayesOpt(
    bounds=problem.domain.double(), objective=problem,
    num_initial_points=20, initial_sampling="sobol", seed=42,
)
best_x, best_score = bo.run(
    n_iterations=10, n_suggestions=4,  # q=4 candidates per iteration
    beta_mean=1.5, beta_variance=1.96, risk_weight=1.96,
    init_config={"maxiter": 100},
    var_config={"num_epochs": 1500, "batch_size": 64, "lr": 1e-2},
    gp_config={"maxiter": 100},
)
```

Each candidate is observed once. The joint MC acquisition rewards epistemic
exploration and penalizes predicted noise standard deviation. Recommendations
maximize `mean - risk_weight * aleatoric_std` over evaluated inputs using a model
refitted after the new observations. That fit is reused in the next iteration.
`beta_variance` controls the acquisition's noise penalty; `risk_weight` controls
the recommendation's penalty (default 1.96, as in `VeBNNBayesOpt`). The best
predicted score can change in either direction after refitting. Training options
use the VeGP GP/network interface rather than VeBNN's SGMCMC sampler options.

## Risk-averse synthetic comparisons (Table 1)

`src/ScaleBO/risk_averse_experiments/` provides VeBNN, VeGP, MV-BTS-RED,
RAHBO and GP-UCB experiments on heteroscedastic Sine and Branin. Evaluation
uses true mean minus alpha times noise **variance**, with equal raw observation
budgets, saved recommendations and independent offline aggregation.

```powershell
python examples/risk_averse_table1/run_comparison.py --profile smoke
python examples/risk_averse_table1/run_comparison.py --profile formal
python examples/risk_averse_table1/collect.py --profile formal
python examples/risk_averse_table1/replay_table1.py
```

See [the comparison guide](examples/risk_averse_table1/README.md) for budgets,
recommendation rules and output files. The historical replay reproduces the
four original Table 1 rows from saved recommendations without retraining;
new runs compare the current five implementations and add a VeGP row.

## Frozen RF and XGBoost optimization problems

The last two main benchmarks in the coauthor package are classifier
hyperparameter tuning problems. Their original functions are
`hpo_pack/hpo_common.py` and `xgb_pack/xgb_common.py` (`evaluate_config`, `Table`).
They are now available under `ScaleBO.problems`, with the frozen data packaged
alongside the wrappers:

```python
from ScaleBO.problems import RandomForestHPO, XGBoostHPO

problem = RandomForestHPO(seed=42)  # or XGBoostHPO(seed=42)
X = problem.candidates[:10]        # actual normalized candidate configurations
Y = problem.observe(X, repeats=1)  # (10, 1), sampled stored balanced accuracies
mean = problem.true_function(X)   # offline evaluation only
noise_std = problem.noise_std(X)  # offline evaluation only
mv_star, best_index = problem.mv_star(alpha=20)  # XGB: alpha=200 or 1000
raw_parameters = problem.parameters(best_index)
```

RF has 1260 three-dimensional candidates and XGBoost has 2000
eight-dimensional candidates, each with 30 stored realizations. Select only
rows of `candidates`, or use `observe_indices(indices, repeats=...)`.
Arbitrary continuous points are rejected; use finite-candidate acquisition
selection for these problems. No classifier training occurs during observation.
The existing synthetic experiment runner has not been extended to tabular BO.

Default `variance_ddof=1` reproduces the original Table 2 reference objective;
choose `variance_ddof=0` to match the revision's empirical-distribution variance.
`sampling_variance` always contains the latter. See the packaged
[data provenance notes](src/ScaleBO/problems/data/README.md) for source hashes
and observation definitions.
