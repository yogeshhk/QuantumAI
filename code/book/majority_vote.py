"""AI for Quantum Computers: how often is a majority vote of several copies wrong?"""
from math import comb


def after_rounds(flip, rounds):
    """Chance that a bit ends up flipped when it may flip once in every round (two flips cancel)."""
    return (1 - (1 - 2 * flip) ** rounds) / 2


def vote_wrong(flip, copies):
    """Chance that more than half of the copies are flipped. Use an odd number of copies."""
    return sum(comb(copies, k) * flip ** k * (1 - flip) ** (copies - k) for k in range(copies // 2 + 1, copies + 1))


if __name__ == "__main__":
    print("one round, flip chance 0.06:", f"one copy {0.06:.4f}, five copies {vote_wrong(0.06, 5):.4f}")
    late = after_rounds(0.06, 5)
    print("five rounds, one vote at the end:", f"one copy {late:.4f}, five copies {vote_wrong(late, 5):.4f}")
