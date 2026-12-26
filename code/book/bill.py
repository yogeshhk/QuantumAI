"""Roadmap: estimate the bill of a run on a cloud device before you send it.

Prices are those of the cheapest device on the Amazon Braket page in December 2026. Read the page again before you plan.
"""
PER_TASK = 0.30          # one circuit with all its shots is one task
PER_SHOT = 0.000425


def bill(circuits, shots):
    return circuits * PER_TASK, circuits * shots * PER_SHOT


def training_circuits(weights, points, steps):
    """Parameter-shift rule: two circuits for each weight and one for the output, for each point and step."""
    return (2 * weights + 1) * points * steps


if __name__ == "__main__":
    cases = {"train the two-moons circuit on the device": training_circuits(24, 80, 150),
             "test 20 points on the device": 20,
             "one kernel table for 300 rows": 300 * 299 // 2}
    for name, circuits in cases.items():
        tasks, shots = bill(circuits, 1000)
        print(f"{name}: {circuits:,} circuits, tasks ${tasks:,.2f} + shots ${shots:,.2f} = ${tasks + shots:,.2f}")
