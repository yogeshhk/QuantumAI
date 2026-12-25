"""Stub core: read the config and provide the simplest classical baseline."""

from collections import Counter
from pathlib import Path

import yaml

DEFAULTS = {"seed": 0, "qubits": 2, "shots": 1000}


def load_config(path):
    """Return DEFAULTS overridden by the keys in the YAML file at `path`."""
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {**DEFAULTS, **loaded}


def majority_baseline_accuracy(train_labels, test_labels):
    """Accuracy of always predicting the most common training label."""
    if not train_labels or not test_labels:
        raise ValueError("train_labels and test_labels must not be empty")
    majority = Counter(train_labels).most_common(1)[0][0]
    return sum(label == majority for label in test_labels) / len(test_labels)
