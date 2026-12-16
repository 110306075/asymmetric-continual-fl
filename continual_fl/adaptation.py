"""Confidence-guided personalization assessment using paired validation Dice scores."""
from dataclasses import dataclass
from collections.abc import Mapping
import math
import numpy as np
from scipy.stats import t


@dataclass(frozen=True)
class Selection:
    n: int
    mean_gain: float | None
    lower_bound: float | None
    predictor: str


def assess_personalization(global_dice: Mapping[str, float],
                           personal_dice: Mapping[str, float], *,
                           min_improvement: float, confidence: float) -> Selection:
    """Select personal iff mean paired gain > threshold AND one-sided LCB > 0.

    Scores must come from the same reserved validation cases, not test data.
    Match by case identifier rather than relying on row order. Insufficient
    pairs conservatively select the global predictor.
    """
    if not math.isfinite(min_improvement) or min_improvement < 0:
        raise ValueError('min_improvement must be finite and nonnegative')
    if not 0 < confidence < 1:
        raise ValueError('confidence must be between zero and one')
    if global_dice.keys() != personal_dice.keys():
        raise ValueError('Global and personal validation case IDs must match')
    keys = list(global_dice)
    g = np.asarray([global_dice[k] for k in keys], dtype=np.float64)
    p = np.asarray([personal_dice[k] for k in keys], dtype=np.float64)
    if not (np.isfinite(g).all() and np.isfinite(p).all()
            and ((0 <= g) & (g <= 1)).all() and ((0 <= p) & (p <= 1)).all()):
        raise ValueError('Dice scores must be finite and between zero and one')
    n = len(keys)
    if n < 2:
        return Selection(n, float((p-g).mean()) if n else None, None, 'global')
    delta = p - g
    mean = float(delta.mean())
    lower = float(mean - t.ppf(confidence, n-1)*delta.std(ddof=1)/np.sqrt(n))
    return Selection(n, mean, lower,
                     'personal' if mean > min_improvement and lower > 0 else 'global')
