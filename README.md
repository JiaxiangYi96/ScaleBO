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
