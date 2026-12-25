"""Simulated market. No real prices, tickers or companies."""

from dataclasses import dataclass

import numpy as np

DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class Portfolio:
    """Pick exactly `pick` assets with equal weights. Lower cost is better."""

    mean: np.ndarray  # yearly mean return, estimated from the simulated days
    covariance: np.ndarray  # yearly covariance, estimated from the same days
    pick: int
    risk_aversion: float

    @property
    def assets(self):
        return len(self.mean)

    def cost(self, chosen):
        """risk_aversion * variance - mean return, for equal weights over the chosen assets."""
        chosen = np.asarray(chosen)
        size = chosen.shape[-1]
        variance = self.covariance[chosen[..., :, None], chosen[..., None, :]].sum(axis=(-1, -2)) / size**2
        return self.risk_aversion * variance - self.mean[chosen].sum(axis=-1) / size


def make_returns(assets, days, seed):
    """Daily returns from a three-factor model with normal noise."""
    rng = np.random.default_rng([seed, assets])
    factor_volatility = np.array([0.16, 0.08, 0.06]) / np.sqrt(DAYS_PER_YEAR)
    loadings = np.column_stack([rng.uniform(0.5, 1.5, assets), rng.normal(0, 1, (assets, 2))])
    own_volatility = rng.uniform(0.10, 0.30, assets) / np.sqrt(DAYS_PER_YEAR)
    drift = rng.uniform(0.02, 0.18, assets) / DAYS_PER_YEAR
    factors = rng.normal(0, 1, (days, 3)) * factor_volatility
    noise = rng.normal(0, 1, (days, assets)) * own_volatility
    return drift + factors @ loadings.T + noise


def make_portfolio(assets, pick, seed, days=504, risk_aversion=3.0):
    if not 0 < pick < assets:
        raise ValueError("pick must be between 1 and assets - 1")
    returns = make_returns(assets, days, seed)
    return Portfolio(
        mean=returns.mean(axis=0) * DAYS_PER_YEAR,
        covariance=np.cov(returns, rowvar=False) * DAYS_PER_YEAR,
        pick=pick,
        risk_aversion=risk_aversion,
    )
