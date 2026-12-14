import json
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / 'ml_models' / 'priority_model.json'
LEVELS = ['Low', 'Medium', 'High']
FEATURES = [
    'injured_ratio',
    'vulnerable_ratio',
    'injured_scale',
    'access_risk',
    'no_hospital',
    'damage',
    'disaster_severity',
]


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def triage_label(row):
    """Field triage rule used to label the synthetic training scenarios."""
    injured_ratio, vulnerable, injured_scale, access, no_hospital, damage, severity = row
    score = (30 * injured_ratio + 12 * vulnerable + 15 * injured_scale + 15 * access
             + 8 * no_hospital + 15 * damage + 5 * severity)
    if score >= 40 or (access == 1.0 and damage >= 2 / 3 and injured_ratio >= 0.05):
        return 2
    if score >= 20:
        return 1
    return 0


def synthetic_dataset(n, seed=7):
    rng = np.random.default_rng(seed)
    X = np.column_stack([
        rng.beta(1.2, 12, n),
        rng.uniform(0.15, 0.55, n),
        np.minimum(rng.exponential(0.35, n), 1),
        rng.choice([0.0, 0.5, 1.0], n, p=[0.55, 0.3, 0.15]),
        rng.choice([0.0, 1.0], n, p=[0.6, 0.4]),
        rng.choice([0.0, 1 / 3, 0.5, 2 / 3, 1.0], n, p=[0.3, 0.25, 0.15, 0.2, 0.1]),
        rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], n, p=[0.3, 0.1, 0.2, 0.25, 0.15]),
    ])
    y = np.array([triage_label(row) for row in X])
    flip = rng.random(n) < 0.05
    y[flip] = rng.integers(0, 3, flip.sum())
    return X, y


CLASS_WEIGHTS = np.array([1.0, 1.0, 2.0])  # missing a High-priority village costs more than over-triaging


def train(X, y, epochs=3000, lr=0.5, l2=1e-3):
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xn = (X - mean) / std
    W = np.zeros((X.shape[1], len(LEVELS)))
    b = np.zeros(len(LEVELS))
    Y = np.eye(len(LEVELS))[y]
    sample_weight = CLASS_WEIGHTS[y][:, None]
    for _ in range(epochs):
        P = _softmax(Xn @ W + b)
        grad = sample_weight * (P - Y) / sample_weight.sum()
        W -= lr * (Xn.T @ grad + l2 * W)
        b -= lr * grad.sum(axis=0)
    return {'weights': W.tolist(), 'bias': b.tolist(), 'mean': mean.tolist(), 'std': std.tolist()}


def predict_proba(model, X):
    X = (np.atleast_2d(X) - np.array(model['mean'])) / np.array(model['std'])
    return _softmax(X @ np.array(model['weights']) + np.array(model['bias']))


def confusion(y_true, y_pred):
    matrix = np.zeros((len(LEVELS), len(LEVELS)), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1
    return matrix


@lru_cache(maxsize=1)
def load_model():
    return json.loads(MODEL_PATH.read_text())
