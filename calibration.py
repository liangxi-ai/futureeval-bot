"""Ensemble pooling, Metaculus-valid CDF construction and proper scoring rules."""

from __future__ import annotations

import math
import statistics
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_OUTCOME_COUNT = 200
MIN_STEP = 5e-5
MAX_STEP = 0.59
OPEN_TAIL = 0.001

# CDFs are assembled as integer millionths so 6-decimal rounding cannot break an invariant.
_UNITS = 1_000_000
_OPEN_TAIL_UNITS = 1_000

# Assumed 10-90% width, as a fraction of the range, when quantiles carry no spread.
_SINGLE_QUANTILE_WIDTH = 0.5
_COLLAPSED_WIDTH = 0.05


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


# --------------------------------------------------------------------------- binary


def aggregate_binary(
    probs: Sequence[float],
    extremize_alpha: float = 1.0,
    lo: float = 0.01,
    hi: float = 0.99,
) -> float:
    """Trimmed mean in log-odds space (the median for 3 members), clamped to [lo, hi]."""
    if not 0.0 < lo <= hi < 1.0:
        raise ValueError("bounds must satisfy 0 < lo <= hi < 1")
    if not extremize_alpha > 0:
        raise ValueError("extremize_alpha must be positive")
    logits = sorted(_logit(_clamp(float(p), 1e-4, 1 - 1e-4)) for p in probs if math.isfinite(p))
    if not logits:
        raise ValueError("no finite probabilities to aggregate")
    trim = max(1, len(logits) // 5) if len(logits) >= 3 else 0
    pooled = statistics.fmean(logits[trim : len(logits) - trim])
    return _clamp(_sigmoid(pooled * extremize_alpha), lo, hi)


# ----------------------------------------------------------------------- continuous


def cdf_size(scaling: Mapping[str, Any]) -> int:
    return int(scaling.get("inbound_outcome_count") or DEFAULT_OUTCOME_COUNT) + 1


def step_limits(outcome_count: int) -> tuple[float, float]:
    """Smallest and largest step accepted between neighbouring CDF points.

    Metaculus scales both limits with the number of outcomes: 0.01/N and 0.2*200/N.
    For a 201-point CDF the real maximum is therefore 0.2, tighter than MAX_STEP.
    """
    min_step = max(MIN_STEP, 0.01 / outcome_count)
    server_max = 0.2 * DEFAULT_OUTCOME_COUNT / outcome_count
    # One or two outcomes cannot reach a total of 1.0 in steps of MAX_STEP.
    max_step = min(MAX_STEP, server_max) if outcome_count * MAX_STEP > 1.0 else min(1.0, server_max)
    return min_step, max_step


def _range(scaling: Mapping[str, Any]) -> tuple[float, float, float | None]:
    lo, hi, zero = scaling.get("range_min"), scaling.get("range_max"), scaling.get("zero_point")
    if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
        raise ValueError("scaling needs finite range_min < range_max")
    if zero is not None and lo <= zero <= hi:
        raise ValueError("zero_point must lie outside [range_min, range_max]")
    return float(lo), float(hi), None if zero is None else float(zero)


def value_to_location(value: float, scaling: Mapping[str, Any]) -> float:
    """Map a real-world value to the CDF x axis (0 = range_min, 1 = range_max)."""
    lo, hi, zero = _range(scaling)
    if zero is None:
        return (value - lo) / (hi - lo)
    ratio = (value - zero) / (lo - zero)
    if ratio <= 0:
        return -math.inf if zero < lo else math.inf
    return math.log(ratio) / math.log((hi - zero) / (lo - zero))


def location_to_value(location: float, scaling: Mapping[str, Any]) -> float:
    lo, hi, zero = _range(scaling)
    if zero is None:
        return lo + (hi - lo) * location
    return zero + (lo - zero) * ((hi - zero) / (lo - zero)) ** location


def _tail_slope(points: list[tuple[float, float]], upper: bool) -> float:
    """Logit-per-location slope beyond the outermost quantile (flattest same-side chord)."""
    edge_x, edge_z = points[-1] if upper else points[0]
    distinct = [(x, z) for x, z in points if abs(x - edge_x) > 1e-9]
    if not distinct:
        width = _SINGLE_QUANTILE_WIDTH if len(points) == 1 else _COLLAPSED_WIDTH
        return 2 * _logit(0.9) / width
    same_side = [(x, z) for x, z in distinct if (z >= 0 if upper else z <= 0)]
    chords = same_side or [distinct[-1] if upper else distinct[0]]
    return min((edge_z - z) / (edge_x - x) for x, z in chords)


def _raw_cdf(
    points: list[tuple[float, float]], num_points: int, open_lower: bool, open_upper: bool
) -> list[float]:
    """Interpolate linearly in logit space, with logistic tails outside the quantiles."""
    xs = [x for x, _ in points]
    zs = [z for _, z in points]
    lower_slope, upper_slope = _tail_slope(points, False), _tail_slope(points, True)
    p_first, p_last = _sigmoid(zs[0]), _sigmoid(zs[-1])

    def lower_tail(x: float) -> float:
        return _sigmoid(zs[0] - lower_slope * (xs[0] - x))

    def upper_tail(x: float) -> float:
        return 1.0 - _sigmoid(zs[-1] + upper_slope * (x - xs[-1]))

    def evaluate(x: float, index: int) -> float:
        if index == 0:
            if open_lower:
                return lower_tail(x)
            # Closed bound: squeeze the tail so that it reaches exactly 0 at range_min.
            floor = lower_tail(0.0)
            span = p_first - floor
            return p_first * (lower_tail(x) - floor) / span if span > 0 else 0.0
        if index == len(xs):
            if open_upper:
                return 1.0 - upper_tail(x)
            floor = upper_tail(1.0)
            span = (1.0 - p_last) - floor
            return 1.0 - (1.0 - p_last) * (upper_tail(x) - floor) / span if span > 0 else 1.0
        x0, x1 = xs[index - 1], xs[index]
        weight = (x - x0) / (x1 - x0) if x1 > x0 else 1.0
        return _sigmoid(zs[index - 1] + weight * (zs[index] - zs[index - 1]))

    cdf = []
    for i in range(num_points):
        x = i / (num_points - 1)
        # cdf[0] is P(value < range_min), so an atom exactly on the bound counts as inside;
        # every other point is P(value <= x).
        index = bisect_left(xs, x) if i == 0 else bisect_right(xs, x)
        cdf.append(evaluate(x, index))
    return cdf


def _spread_excess(steps: list[int], cap: int) -> None:
    """Move mass above the cap into the nearest buckets that still have room."""
    count = len(steps)
    for i in range(count):
        excess = steps[i] - cap
        if excess <= 0:
            continue
        steps[i] = cap
        for distance in range(1, count):
            sides = [j for j in (i - distance, i + distance) if 0 <= j < count and steps[j] < cap]
            for position, j in enumerate(sides):
                share = excess if position == len(sides) - 1 else (excess + 1) // 2
                moved = min(share, cap - steps[j])
                steps[j] += moved
                excess -= moved
            if excess == 0:
                break


def enforce_cdf_invariants(cdf: Sequence[float], scaling: Mapping[str, Any]) -> list[float]:
    """Return the closest-in-spirit CDF that satisfies every Metaculus constraint."""
    count = len(cdf) - 1
    if count < 1:
        raise ValueError("a CDF needs at least 2 points")
    if not all(math.isfinite(value) for value in cdf):
        raise ValueError("CDF contains non-finite values")
    open_lower = bool(scaling.get("open_lower_bound"))
    open_upper = bool(scaling.get("open_upper_bound"))
    min_step, max_step = step_limits(count)
    # One unit inside each limit so float subtraction cannot land just outside it.
    min_units = math.floor(min_step * _UNITS) + 1
    max_units = math.ceil(max_step * _UNITS) - 1 if max_step < 1.0 else _UNITS

    monotonic: list[float] = []
    for value in cdf:
        value = _clamp(float(value), 0.0, 1.0)
        monotonic.append(max(value, monotonic[-1]) if monotonic else value)

    min_below = _OPEN_TAIL_UNITS if open_lower else 0
    min_above = _OPEN_TAIL_UNITS if open_upper else 0
    below = max(min_below, round(monotonic[0] * _UNITS)) if open_lower else 0
    above = max(min_above, _UNITS - round(monotonic[-1] * _UNITS)) if open_upper else 0
    outside_limit = _UNITS - count * min_units
    if outside_limit < min_below + min_above:
        raise ValueError("too many CDF points to satisfy the minimum step")
    if below + above > outside_limit:
        spare = outside_limit - min_below - min_above
        extra_below, extra_above = below - min_below, above - min_above
        below = min_below + spare * extra_below // (extra_below + extra_above)
        above = min(above, outside_limit - below)

    # Closed bounds are pinned, which folds mass outside them into the edge buckets.
    anchored = [below / _UNITS, *monotonic[1:-1], 1.0 - above / _UNITS]
    extras = [max(0.0, b - a - min_units / _UNITS) for a, b in zip(anchored, anchored[1:])]
    total = math.fsum(extras)
    if total <= 0:
        extras, total = [1.0] * count, float(count)

    extra_units = _UNITS - below - above - count * min_units
    steps, running, placed = [], 0.0, 0
    for i, extra in enumerate(extras):
        running += extra
        target = extra_units if i == count - 1 else min(extra_units, round(extra_units * running / total))
        steps.append(min_units + target - placed)
        placed = target
    _spread_excess(steps, max_units)

    result, level = [below / _UNITS], below
    for step in steps:
        level += step
        result.append(level / _UNITS)
    return result


def validate_cdf(cdf: Sequence[float], scaling: Mapping[str, Any]) -> list[str]:
    """List every Metaculus constraint the CDF violates (empty when valid)."""
    expected = cdf_size(scaling)
    if len(cdf) != expected:
        return [f"expected {expected} CDF points, got {len(cdf)}"]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in cdf):
        return ["CDF contains non-finite values"]
    problems = []
    min_step, max_step = step_limits(expected - 1)
    steps = [b - a for a, b in zip(cdf, cdf[1:])]
    if min(steps) < min_step - 1e-9:
        problems.append(f"smallest step {min(steps):.7f} is below {min_step:.7f}")
    if max(steps) > max_step + 1e-9:
        problems.append(f"largest step {max(steps):.4f} is above {max_step:.4f}")
    if scaling.get("open_lower_bound"):
        if cdf[0] < OPEN_TAIL:
            problems.append("open lower bound needs cdf[0] >= 0.001")
    elif cdf[0] != 0.0:
        problems.append("closed lower bound needs cdf[0] == 0")
    if scaling.get("open_upper_bound"):
        if cdf[-1] > 1.0 - OPEN_TAIL:
            problems.append("open upper bound needs cdf[-1] <= 0.999")
    elif cdf[-1] != 1.0:
        problems.append("closed upper bound needs cdf[-1] == 1")
    return problems


def build_numeric_cdf(
    quantiles_dict: Mapping[float, float],
    scaling: Mapping[str, Any],
    num_points: int = 201,
) -> list[float]:
    """Turn elicited quantiles {probability: value} into a valid Metaculus CDF."""
    pairs = [
        (float(p), float(v))
        for p, v in quantiles_dict.items()
        if 0.0 < float(p) < 1.0 and math.isfinite(float(v))
    ]
    if not pairs:
        raise ValueError("no usable quantiles")
    open_lower = bool(scaling.get("open_lower_bound"))
    open_upper = bool(scaling.get("open_upper_bound"))
    # Pairing sorted probabilities with sorted values repairs crossed quantiles.
    probabilities = sorted(p for p, _ in pairs)
    values = sorted(v for _, v in pairs)
    points = [
        (
            _clamp(
                value_to_location(value, scaling),
                -1.0 if open_lower else 0.0,
                2.0 if open_upper else 1.0,
            ),
            _logit(p),
        )
        for p, value in zip(probabilities, values)
    ]
    return enforce_cdf_invariants(_raw_cdf(points, num_points, open_lower, open_upper), scaling)


def aggregate_cdfs(cdf_list: Sequence[Sequence[float]], scaling: Mapping[str, Any]) -> list[float]:
    """Pointwise median of ensemble CDFs, then re-enforce every invariant."""
    if not cdf_list:
        raise ValueError("no CDFs to aggregate")
    if len({len(cdf) for cdf in cdf_list}) != 1:
        raise ValueError("CDFs have different lengths")
    return enforce_cdf_invariants([statistics.median(column) for column in zip(*cdf_list)], scaling)


def cdf_quantile(cdf: Sequence[float], probability: float, scaling: Mapping[str, Any]) -> float:
    """Value at a probability; clamps to the range edge when it falls outside the bounds."""
    if probability <= cdf[0]:
        return location_to_value(0.0, scaling)
    if probability >= cdf[-1]:
        return location_to_value(1.0, scaling)
    i = bisect_left(cdf, probability)
    weight = (probability - cdf[i - 1]) / (cdf[i] - cdf[i - 1])
    return location_to_value((i - 1 + weight) / (len(cdf) - 1), scaling)


# ------------------------------------------------------------------ multiple choice


def _normalize_with_floor(weights: list[float], floor: float) -> list[float]:
    """Scale weights to sum to 1 with every entry at or above the floor."""
    floored: set[int] = set()
    while True:
        free_mass = 1.0 - floor * len(floored)
        free_total = math.fsum(w for i, w in enumerate(weights) if i not in floored)
        scaled = [
            floor if i in floored else w * free_mass / free_total for i, w in enumerate(weights)
        ]
        low = {i for i, value in enumerate(scaled) if value < floor and i not in floored}
        if not low:
            return scaled
        floored |= low


def aggregate_multiple_choice(
    dicts: Sequence[Mapping[str, float]],
    options: Sequence[str],
    min_prob: float = 0.005,
) -> dict[str, float]:
    """Geometric-mean pool over the exact options, floored and summing to exactly 1.0."""
    if not options or len(set(options)) != len(options):
        raise ValueError("options must be non-empty and unique")
    if not min_prob > 0:
        raise ValueError("min_prob must be positive")
    members = []
    for forecast in dicts:
        raw = [float(forecast.get(option, 0.0)) for option in options]
        raw = [value if math.isfinite(value) and value > 0 else 0.0 for value in raw]
        total = math.fsum(raw)
        if total > 0:
            members.append([max(value / total, 1e-4) for value in raw])
    if not members:
        raise ValueError("no usable multiple choice forecasts")
    if len(options) == 1:
        return {options[0]: 1.0}

    pooled = [math.exp(statistics.fmean(map(math.log, column))) for column in zip(*members)]
    floor = min(min_prob, 0.5 / len(options))
    result = [round(p, 6) for p in _normalize_with_floor(pooled, floor)]
    largest = max(range(len(result)), key=result.__getitem__)
    for _ in range(5):
        drift = 1.0 - sum(result)
        if drift == 0.0:
            break
        result[largest] += drift
    return dict(zip(options, result))


# -------------------------------------------------------------------------- scoring


def brier_score(prob: float, outcome: bool | int) -> float:
    """Squared error of a binary forecast (0 is perfect, 1 is worst)."""
    return (float(prob) - (1.0 if outcome else 0.0)) ** 2


def log_score(prob: float, outcome: bool | int) -> float:
    """Natural log of the probability given to what happened (0 is perfect)."""
    p = _clamp(float(prob), 1e-9, 1 - 1e-9)
    return math.log(p if outcome else 1.0 - p)
