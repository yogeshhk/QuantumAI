"""Simulated delivery area. No real addresses, roads or customers."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Round:
    """One van leaves the depot, visits every stop once and returns. `minutes[a, b]` is the time from a to b."""

    minutes: np.ndarray  # place 0 is the depot, places 1 to n are the stops

    @property
    def stops(self):
        return len(self.minutes) - 1

    def cost(self, orders):
        """Total minutes for each row of `orders`. Stops are numbered from 0 here, without the depot."""
        orders = np.asarray(orders) + 1
        legs = self.minutes[orders[..., :-1], orders[..., 1:]].sum(axis=-1)
        return self.minutes[0, orders[..., 0]] + legs + self.minutes[orders[..., -1], 0]


def make_round(stops, seed, side_km=10.0, km_per_hour=25.0, traffic=0.3):
    """Random places in a square. Traffic adds up to `traffic` of the time, separately for each direction."""
    if stops < 3:
        raise ValueError("at least 3 stops are needed")
    rng = np.random.default_rng([seed, stops])
    places = rng.uniform(0, side_km, (stops + 1, 2))
    km = np.linalg.norm(places[:, None] - places[None, :], axis=-1)
    minutes = km / km_per_hour * 60 * (1 + rng.uniform(0, traffic, km.shape))
    return Round(minutes=minutes)
