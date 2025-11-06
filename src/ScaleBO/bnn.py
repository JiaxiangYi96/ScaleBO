import torch
import torch.nn as nn
from botorch.models.model import Model
from botorch.posteriors import Posterior
from botorch.models.transforms import Normalize, Standardize

# import your sampler class
from CoBayesUQ.methods.bayes_sampler import BayesSampler
from CoBayesUQ.networks import MLP


from torch.func import functional_call
# ==============================================================
# Posterior container (BoTorch-compatible)
# ==============================================================

class BNNPosterior(Posterior):
    def __init__(self, samples: torch.Tensor):
        """
        samples: (S, N, D)
        """
        self._samples = samples
        self._mean = samples.mean(dim=0)      # (N, D)
        self._variance = samples.var(dim=0)   # (N, D)

        # optional: cache event shape
        self._event_shape = self._mean.shape[1:]  # (D,) 或多输出时的形状

    # ---- BoTorch Posterior required properties ----
    @property
    def mean(self) -> torch.Tensor:
        return self._mean

    @property
    def variance(self) -> torch.Tensor:
        return self._variance

    @property
    def device(self) -> torch.device:
        return self._samples.device

    @property
    def dtype(self) -> torch.dtype:
        return self._samples.dtype

    # 有些代码会访问 event_shape；不是抽象必须，但实现更稳妥
    @property
    def event_shape(self):
        return self._event_shape

    # ---- Sampling from posterior predictive ----
    def rsample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:

        S, N, D = self._samples.shape
        if len(sample_shape) == 0:
            # 单样本：随机挑一条权重样本的预测
            idx = torch.randint(0, S, (1,), device=self.device)
            return self._samples[idx].squeeze(0)  # (N, D)
        else:
            # 多样本：在已有 S 条样本里按索引重采样
            num_draws = int(torch.tensor(sample_shape).numel()) if len(sample_shape) == 1 else sample_shape[0]
            idx = torch.randint(0, S, sample_shape, device=self.device)  # sample_shape
            # idx 的每个元素是 [0, S) 的整数，把它映射到样本维
            # 结果形状: sample_shape + (N, D)
            return self._samples[idx, ...]


# ==============================================================
# SingleTaskBNN Model
# ==============================================================
class SingleTaskBNN(Model):
    """BoTorch-style wrapper for Bayesian neural network with pSGLD/SGHMC sampling."""

    def __init__(
        self,
        train_X: torch.Tensor,
        train_Y: torch.Tensor,
        inference_method: str = "pSGLD",
        lr: float = 1e-3,
        noise_level: float = 1e-6,
        device: torch.device = torch.device("cpu"),
        outcome_transform: Standardize | None = None,
        input_transform: Normalize | None = None,
        net: nn.Module | None = None,
        seed: int = 42,
    ):
        super().__init__()
        self.seed = seed
        self.device = device
        self.train_X = train_X.to(device)
        self.train_Y = train_Y.to(device)

        # store transforms (if provided)
        if input_transform is not None:
            self.input_transform = input_transform
        else:
            # use default normalization
            self.input_transform = Normalize(d=train_X.shape[-1],
                                             bounds=None,)
        
        if outcome_transform is not None:
            self.outcome_transform = outcome_transform
        else:
            self.outcome_transform = Standardize(m=train_Y.shape[-1],)

        in_dim = train_X.shape[-1]
        out_dim = train_Y.shape[-1]

        if net is None:
            self.net = MLP(
                        input_size=in_dim,
                        hidden_sizes=[128, 128],
                        activations=["Tanh", "Tanh"],
                        output_size=out_dim,
                        prior_mu=0.0,
                        prior_sigma=100.0,
                    )
        else:
            self.net = net
        self.sampler: BayesSampler = BayesSampler(
            net=self.net, 
            noise_var=torch.tensor(noise_level, dtype=torch.double),
            seed=self.seed,
            device=device
        )
        self.sampler.configure_loss_function("NLLLoss")
        self.sampler.configure_sampler_info(inference_method=inference_method,
                                            lr=lr)

    # ------------------------------------------------------------
    # fit model (sampling)
    # ------------------------------------------------------------
    def fit(
        self,
        num_epochs: int = 1000,
        burn_in_epochs: int = 100,
        mix_epochs: int = 10,
        batch_size: int | None = None,
    ):
        
        if batch_size is None:
            batch_size = self.train_X.size(0)
        self.sampler.sample_posterior(
            x=self.input_transform(self.train_X),
            y=self.outcome_transform(self.train_Y)[0],
            num_epochs=num_epochs,
            burn_in_epochs=burn_in_epochs,
            mix_epochs=mix_epochs,
            batch_size=batch_size,
            verbose=False,
        )
        return self

    # ------------------------------------------------------------
    # posterior computation (BoTorch API)
    # ------------------------------------------------------------
    def posterior(self, X: torch.Tensor, **kwargs) -> Posterior:

        X = X.to(self.device)
        X = self.input_transform(X)

        preds = []
        for sd in self.sampler.nets:                 # each sd is a full state_dict
            # torch.func.functional_call expects a dict of {name: tensor} for both
            params_and_buffers = dict(sd)            # includes params & buffers
            y = functional_call(self.net, params_and_buffers, (X,), kwargs=None)
            preds.append(y)  

        samples = torch.stack(preds, dim=0)
        
        samples = self.outcome_transform.untransform(samples)[0]

        return BNNPosterior(samples)
    
    @property
    def num_outputs(self) -> int:
        return self.train_Y.shape[-1]
