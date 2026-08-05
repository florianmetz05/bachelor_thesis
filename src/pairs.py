import numpy as np
import pandas as pd

from src.data import EU_UNEMPLOYMENT, EU_CPI, EXCLUDED_SERIES, LOG_VAR_TYPES

# ─────────────────────────────────────────────────────────────────────────────
# Pair selection for the bivariate VAR comparison — MSW (2006) Section 5
# ─────────────────────────────────────────────────────────────────────────────
# MSW pair 170 series into bivariate VARs, drawing a stratified random subsample
# (2000 pairs) because full enumeration is intractable. Their one structural
# restriction: pairs are always drawn ACROSS their five series categories, never
# within — so two series of the same kind are never paired.
#
# Two pair groups are used here:
#   1. phillips_pairs()  — (unemployment, CPI) per country. Economically motivated,
#      gives the VAR a genuine cross-variable relationship to exploit, and comes
#      with a testable prior on the sign/lag structure.
#   2. random_pairs()    — ~100 pairs drawn across countries AND variable types,
#      with the single constraint that the two series must not share a variable
#      type (the analogue of MSW's cross-category rule). Same-country and
#      cross-country pairs are both allowed.
#
# Why exclude same-variable-type pairs: EU series of the same type (e.g. French
# CPI vs German CPI) are mechanically highly correlated through shared monetary
# policy and harmonised HICP methodology. Those are near-duplicate pairs, not
# "no relationship" pairs, so they would distort the random baseline and risk
# near-collinear regressor matrices.
#
# Why random pairs at all, given most have no economic story: they are the null
# baseline. With no real cross-variable information the VAR degenerates toward
# the univariate AR, which is exactly what makes them useful for judging whether
# the direct-vs-iterated ranking found on the Phillips-curve pairs reflects real
# multivariate structure or is indistinguishable from noise.


def var_type_of(name: str) -> str:
    # "austria_unemployment" -> "unemployment", "germany_bond_yield" -> "bond_yield"
    return name.split("_", 1)[1]


def country_of(name: str) -> str:
    # "austria_unemployment" -> "austria"
    return name.split("_", 1)[0]


def phillips_pairs(available: list[str] | None = None) -> list[tuple[str, str]]:
    # (unemployment, CPI) for every country that has BOTH series available.
    # EXCLUDED_SERIES drops latvia/lithuania/poland CPI, so those countries have
    # no valid pair — 14 pairs remain out of 17 countries.
    if available is None:
        available = [n for n in {**EU_UNEMPLOYMENT, **EU_CPI} if n not in EXCLUDED_SERIES]
    available_set = set(available)

    pairs = []
    for name in EU_UNEMPLOYMENT:
        country = country_of(name)
        cpi = f"{country}_cpi"
        if name in available_set and cpi in available_set:
            pairs.append((name, cpi))
    return pairs


def random_pairs(available: list[str], n_pairs: int = 100, seed: int = 42) -> list[tuple[str, str]]:
    # Draw n_pairs distinct unordered pairs uniformly from all cross-variable-type
    # combinations. Rejection sampling on the variable-type constraint; duplicates
    # are skipped so the same pair is never evaluated twice.
    rng = np.random.default_rng(seed)
    names = sorted(available)

    if len(names) < 2:
        raise ValueError("Need at least two series to form pairs.")

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    # Guard against an unsatisfiable request (e.g. all series share one type).
    max_attempts = 200 * n_pairs

    for _ in range(max_attempts):
        if len(pairs) >= n_pairs:
            break
        i, j = rng.choice(len(names), size=2, replace=False)
        a, b = names[i], names[j]
        if var_type_of(a) == var_type_of(b):
            continue                       # MSW cross-category rule
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((a, b))

    if len(pairs) < n_pairs:
        print(f"  ⚠  random_pairs: only {len(pairs)} distinct pairs found (requested {n_pairs}).")

    return pairs


def align_pair(
    raw_i: pd.Series,
    raw_j: pd.Series,
    d_i: int,
    d_j: int,
    name_i: str,
    name_j: str,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    # Build the T x 2 panel for one pair, calendar-aligned.
    #
    # Two separate alignment problems have to be solved, in this order:
    #   1. The two raw series can span different date ranges (they come from
    #      different FRED series), so first intersect their raw windows. The
    #      per-variable-type windows used for the univariate run do not help
    #      here — those align countries within a type, not types within a pair.
    #   2. Differencing drops d observations off the FRONT of a series, so if
    #      d_i != d_j the two differenced arrays no longer start on the same
    #      date. Trim the first |d_i - d_j| values off whichever series was
    #      differenced fewer times.
    #
    # d_i/d_j are reused from the univariate make_stationary() run rather than
    # re-tested on this window, so a series keeps one integration order across
    # the whole thesis regardless of which pair it appears in.
    joined = pd.concat([raw_i.rename("i"), raw_j.rename("j")], axis=1, join="inner").dropna()
    if joined.empty:
        raise ValueError(f"No overlapping dates for {name_i} and {name_j}.")

    y_i = joined["i"].to_numpy(dtype=float)
    y_j = joined["j"].to_numpy(dtype=float)

    # Same log transform as make_stationary, applied per variable type.
    if var_type_of(name_i) in LOG_VAR_TYPES:
        y_i = np.log(y_i)
    if var_type_of(name_j) in LOG_VAR_TYPES:
        y_j = np.log(y_j)

    for _ in range(d_i):
        y_i = np.diff(y_i)
    for _ in range(d_j):
        y_j = np.diff(y_j)

    # Both arrays now end on the same date; trim the front so they also start there.
    n = min(len(y_i), len(y_j))
    Y = np.column_stack([y_i[-n:], y_j[-n:]])
    dates = joined.index[-n:]

    return Y, dates


def build_pair_panels(
    pairs: list[tuple[str, str]],
    raw: dict[str, pd.Series],
    integration_order: dict[str, int],
) -> dict[str, dict]:
    # Assemble every pair into a ready-to-forecast panel.
    # Returns {pair_name: {"Y", "dates", "names", "integration_orders"}}, keyed by
    # "series_i__series_j" so results/plots can be cached per pair like per series.
    panels = {}
    for name_i, name_j in pairs:
        if name_i not in raw or name_j not in raw:
            continue
        Y, dates = align_pair(
            raw[name_i], raw[name_j],
            integration_order[name_i], integration_order[name_j],
            name_i, name_j,
        )
        panels[f"{name_i}__{name_j}"] = {
            "Y":                  Y,
            "dates":              dates,
            "names":              (name_i, name_j),
            "integration_orders": (integration_order[name_i], integration_order[name_j]),
        }
    return panels
