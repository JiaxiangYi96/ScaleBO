import torch
from torch import Tensor
import math


class HeterNoisyFunction:
    """_summary_
    """

    def __init__(self,):
        self.optimum = None   # if known: max value achievable
        self.optimal_scheme = None  # if known: input at which max is achieved

    def observe(self, x: Tensor, repeats: int = 5) -> Tensor:
        """Observe the function value at the given input.

        Parameters
        ----------
        x : Tensor
            The input tensor of shape (n, d).

        Returns
        -------
        Tensor
            The observed function values of shape (n, 1).
        """
        raise NotImplementedError("Subclasses should implement this method.")

    @staticmethod
    def true_function(x: Tensor) -> Tensor:
        """Evaluate the true function value at the given input (without noise).

        Parameters
        ----------
        x : Tensor
            The input tensor of shape (n, d).

        Returns
        -------
        Tensor
            The true function values of shape (n, 1).
        """
        raise NotImplementedError("Subclasses should implement this method.")

    @staticmethod
    def noise_std(x: Tensor) -> Tensor:
        """Evaluate the heteroscedastic noise level at the given input.

        Parameters
        ----------
        x : Tensor
            The input tensor of shape (n, d).

        Returns
        -------
        Tensor
            The noise levels of shape (n, 1).
        """
        raise NotImplementedError("Subclasses should implement this method.")


class HeteroSine(HeterNoisyFunction):
    """
    One-dimensional sine function with two global optimizers with different noise level.
    Noise in the measurements is zero-mean Gaussian with heteroscedastic
    (i.e., input-dependent) variance induced by sigmoid function.
    This results into small noise on [0, 1] and higher noise on (1, 2].

    Reference:
    - https://github.com/Avidereta/risk-averse-hetero-bo.git
    """

    def __init__(self):
        super().__init__()
        self.optimum = 1 # noiseless value at the optimal scheme
        self.optimal_scheme = torch.tensor([[0.25]]) # 1.25 is not optimal because of t he noise
        self.domain = torch.tensor([[0.0], [2.0]])  # input domain [0, 2]

    def observe(self, x: Tensor, repeats: int = 5) -> Tensor:
        y_true = self.true_function(x)
        sigma = self.noise_std(x)
        y_true = torch.cat([y_true] * repeats, dim=1)
        y = y_true + sigma.reshape((-1, 1)) * torch.randn_like(y_true)
        return y

    @staticmethod
    def true_function(x: Tensor) -> Tensor:
        y_true = torch.sin(x * (2 * math.pi))
        return y_true.reshape((-1, 1))

    @staticmethod
    def noise_std(x: Tensor) -> Tensor:
        sigma = torch.sigmoid((x - 1) * 30) * 0.5 + 0.1
        return sigma




class HeteroBranin(HeterNoisyFunction):
    """
    Two-dimensional Negated Branin function with three global optimizers:
    A=(9.4, 2.5), B=(pi, 2.3), C=(-pi, 12.3) with different noise levels.
    Noise in the measurements is zero-mean Gaussian with heteroscedastic
    (i.e., input-dependent) variance induced by two-dimensional sigmoid
    function. This results into noisy evaluations with A being the noisiest
    input and C with the least noise.

    Reference:
    - https://github.com/Avidereta/risk-averse-hetero-bo.git
    """

    def __init__(self, ):
        super().__init__()
        self.optimal_scheme = torch.tensor([[-math.pi, 12.3]])
        self.optimum = -0.397887 # noiseless value at the optimal scheme
        self.domain = torch.tensor([[-5.0, 0.0], [10.0, 15.0]])

    def observe(self, x: Tensor, repeats: int = 5) -> Tensor:
        y_true = self.true_function(x)
        sigma = self.noise_std(x)
        y_true = torch.cat([y_true] * repeats, dim=1)
        y = y_true + sigma.reshape((-1, 1)) * torch.randn_like(y_true)
        return y

    @staticmethod
    def true_function(x: Tensor) -> Tensor:
        x1 = x[:, 0]
        x2 = x[:, 1]
        a = 1.0
        b = 5.1 / (4 * math.pi ** 2)
        c = 5.0 / math.pi
        r = 6.0
        s = 10.0
        t = 1.0 / (8 * math.pi)

        y = a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2 + s * (1 - t) * torch.cos(x1) + s
        return -(y).reshape((-1, 1))

    @staticmethod
    def noise_std(x: Tensor) -> Tensor:
        var1 = HeteroBranin._get_noise_var_1d(x[:, 0].reshape(-1, 1), sigma=2.0, shift=3.2)
        var2 = HeteroBranin._get_noise_var_1d(x[:, 1].reshape(-1, 1), sigma=2.0, shift=0.0)
        return torch.sqrt(var1 * var2)

    @staticmethod
    def _get_noise_var_1d(x: Tensor, sigma: float = 2.0, shift: float = 2.0) -> Tensor:
        return torch.sigmoid((x - shift) * 2) * sigma + 0.2

