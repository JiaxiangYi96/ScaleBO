# Frozen RF / XGBoost HPO benchmarks

These files are unmodified copies from the user-supplied
`examples/vera_bo_coauthor_20261025` handoff. `provenance.json` records their
original relative paths and SHA-256 digests. The handoff's original source,
protocol and dataset provenance remain in its `hpo_pack/` and `xgb_pack/`.

| File | Contents | Shape |
|---|---|---|
| rf_benchmark.npz | scores, raw RF configs | 1260 x 30 scores; 1260 x 3 configs |
| xgb_benchmark.npz | scores, raw XGB configs | 2000 x 30 scores; 2000 x 8 configs |
| xgb_configs.npz | original normalized LHC U, raw params, parameter names | 2000 x 8 |

Scores are balanced accuracies. One BO observation draws one stored score
uniformly with replacement. Repeated observations do not retrain classifiers.
RF used a random half of a time-ordered training pool and a fixed future
validation window on credit-card fraud. XGB used a fixed training/validation
split on Adult income, with training randomness supplied by the model seed
and row/column subsampling.

Original Table 2 reference variance used `ddof=1`, which is the wrappers'
default. The revision code uses `ddof=0`, the exact population variance of
the uniform empirical observation distribution; select that convention
explicitly with `variance_ddof=0`. `sampling_variance` always exposes ddof=0.
Do not mix statistics from these two conventions in the same comparison.

The wrappers are **finite-domain** objectives. Use `problem.candidates` or
`observe_indices`; do not pass arbitrary continuous Sobol/acquisition points
to `observe` unless you explicitly project them to a candidate first. The
unit-cube `domain` is a bounding box, not permission to evaluate arbitrary
points inside it. Preserve XGB candidate row ordering and its shipped U;
reconstructing U from rounded raw integer parameters would change it.

The data are packaged with ScaleBO, so the coauthor examples directory is
not needed at runtime. No scikit-learn, XGBoost, raw classifier dataset or
internet connection is needed to use these frozen benchmarks.
