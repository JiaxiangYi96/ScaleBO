# ScaleBO

ScaleBO implements **VeRA-BO**, a replication-free Bayesian optimization
framework for objectives with input-dependent noise. It learns expected
performance and observation variance from one noisy observation per design.
Its acquisition rewards epistemic uncertainty to guide exploration and
penalizes aleatoric variance to favor reliable designs. The mean surrogate
can be a Bayesian neural network (VeBNN) or a Gaussian process (VeGP).

![Paper Figure 1 showing VeRA-BO learning to favor the quieter of two Sine peaks](assets/figure1.png)

*Figure 1 from the paper. On the heteroscedastic Sine benchmark, the risk
penalty favors the quieter of two peaks with the same expected performance.*

## Install

From the repository root, using Python 3.12:

```bash
python -m pip install -e . "botorch==0.17.2" "git+https://github.com/bessagroup/VeBNN.git@e4033315586974383fbf26025c302e9b07c7c916" jupyterlab
python -m jupyter lab
```

## Notebooks

| Notebook | What it shows |
| --- | --- |
| [VeRA-BO on heteroscedastic Sine](tutorial/vera_bo_sine.ipynb) | Follow each optimization round and switch between GP and BNN mean surrogates. |
| [VeGP regression](tutorial/trainer_validation/vegp_with_mlp.ipynb) | Fit GP mean models and an MLP variance model, then visualize both uncertainty components. |
| [VeBNN regression](tutorial/trainer_validation/vebnn_with_mlp.ipynb) | Fit a neural mean and a separate variance network on the same one-dimensional regression problem. |
| [BNN regression](tutorial/trainer_validation/bnn_with_mlp.ipynb) | Fit the Bayesian neural network baseline with a fixed observation variance. |
| [Heteroscedastic test functions](tutorial/rahbo_validation/heter_noisy_function.ipynb) | Inspect the Sine and Branin means, noise levels, and sampled observations. |
| [Replicated RAHBO baseline](tutorial/rahbo_validation/risk_averse_bo.ipynb) | Run risk-averse BO with repeated observations on Sine. |
| [One-dimensional BO](tutorial/one_dimensional_bo_visualization.ipynb) | Visualize the surrogate and acquisition as standard Bayesian optimization progresses. |

## Citation

```bibtex
@inproceedings{yi2027vera,
  title     = {Replication-Free Risk-Averse Bayesian Optimization via Disentangled Uncertainty Learning},
  author    = {Yi, Jiaxiang and Song, Guofeng and Cheng, Ji},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
