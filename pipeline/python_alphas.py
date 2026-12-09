"""Generate bounded, self-contained BRAIN Python Alpha search candidates."""

from __future__ import annotations

from dataclasses import replace

from .schemas import AlphaCandidate, Hypothesis, Provenance


PYTHON_LOOKBACKS = (5, 10, 20, 60, 120, 260)
SKIPPED_MOMENTUM_LOOKBACKS = (63, 126, 252)
VOL_SCALED_LOOKBACKS = (20, 60, 120, 260)
PROXY_PROVENANCE = Provenance(
    source="pipeline/python_alphas.py",
    locator="benchmark-free proxy",
    excerpt="Uses cross-sectional close-return information because the paper's S&P 500 benchmark series is not a verified per-instrument input field.",
)


def _close_momentum_code(
    lookback: int,
    *,
    rank_signal: bool = True,
    direction: str = "momentum",
    skip_days: int = 0,
    volatility_scaled: bool = False,
) -> str:
    rank_block = """
    valid = np.isfinite(signal) & universe
    ranks = np.full(signal.shape, np.nan, dtype=np.float32)
    if np.any(valid):
        order = np.argsort(signal[valid], kind=\"mergesort\")
        ranked = np.empty(order.shape[0], dtype=np.float32)
        ranked[order] = np.linspace(0.0, 1.0, order.shape[0], dtype=np.float32)
        ranks[valid] = ranked
        signal = ranks
""" if rank_signal else ""
    final_signal = "signal" if direction == "momentum" else "-signal"
    current_back = 1 + skip_days
    past_back = 1 + skip_days + lookback
    volatility_block = f'''    history_end = {-skip_days} if {skip_days} else None
    history_start = -({skip_days} + 22)
    volatility_prices = prices[history_start:history_end]
    daily_returns = volatility_prices[1:] / volatility_prices[:-1] - np.float32(1.0)
    volatility = np.nanstd(daily_returns, axis=0).astype(np.float32)
    valid_volatility = np.isfinite(volatility) & (volatility > np.float32(1e-6))
    signal[valid_volatility] = signal[valid_volatility] / volatility[valid_volatility]
    signal[~valid_volatility] = np.nan
''' if volatility_scaled else ""
    return f'''from brain.alphas import alpha
import numpy as np


@alpha(data=["close"], store=[])
def paper_alpha(data, store):
    # Benchmark-free close-return proxy; this is not an exact index-relative replication.
    prices = data.close.astype(np.float32, copy=False)
    universe = data.universe[-1].astype(bool, copy=False)
    signal = np.full(prices.shape[1], np.nan, dtype=np.float32)
    if prices.shape[0] > {lookback + skip_days}:
        current = prices[-{current_back}]
        past = prices[-{past_back}]
        valid = np.isfinite(current) & np.isfinite(past) & (np.abs(past) > np.float32(1e-12))
        signal[valid] = (current[valid] / past[valid] - np.float32(1.0)).astype(np.float32)
{volatility_block.rstrip()}
{rank_block.rstrip()}
    signal[~universe] = np.nan
    return {final_signal}.astype(np.float32)
'''


def _multi_horizon_code(lookbacks: tuple[int, ...]) -> str:
    windows = ", ".join(str(item) for item in lookbacks)
    return f'''from brain.alphas import alpha
import numpy as np


@alpha(data=["close"], store=[])
def paper_alpha(data, store):
    # Benchmark-free multi-horizon proxy; this is not an exact index-relative replication.
    prices = data.close.astype(np.float32, copy=False)
    universe = data.universe[-1].astype(bool, copy=False)
    signal = np.zeros(prices.shape[1], dtype=np.float32)
    counts = np.zeros(prices.shape[1], dtype=np.float32)
    for window in ({windows},):
        if prices.shape[0] <= window:
            continue
        current = prices[-1]
        past = prices[-1 - window]
        valid = np.isfinite(current) & np.isfinite(past) & (np.abs(past) > np.float32(1e-12))
        signal[valid] += (current[valid] / past[valid] - np.float32(1.0)).astype(np.float32)
        counts[valid] += np.float32(1.0)
    signal = np.divide(signal, counts, out=np.full(signal.shape, np.nan, dtype=np.float32), where=counts > 0)
    signal[~universe] = np.nan
    return signal.astype(np.float32)
'''


def generate_python_candidates(
    paper_id: str,
    hypothesis: Hypothesis,
    *,
    region: str = "USA",
    universe: str = "TOP3000",
    delay: int = 1,
    neutralization: str = "SUBINDUSTRY",
) -> list[AlphaCandidate]:
    """Generate bidirectional price-return variants without inventing fields.

    The paper's S&P 500 benchmark series is not a normal per-instrument input
    field in the current registry, so these are explicitly benchmark-free
    relative-return proxies. They are useful for testing the pipeline and must
    not be described as exact reproductions of the paper's classifier.
    """

    category = hypothesis.category.lower()
    candidates: list[AlphaCandidate] = []
    if any(token in category for token in ("relative", "lookback", "momentum", "reversal", "regime", "walk-forward")):
        variants = [(lookback, 0, f"d{lookback}", False) for lookback in PYTHON_LOOKBACKS]
        variants.extend(
            (lookback, 21, f"12_1_d{lookback}", False)
            for lookback in SKIPPED_MOMENTUM_LOOKBACKS
        )
        variants.extend(
            (lookback, 0, f"vol_d{lookback}", True)
            for lookback in VOL_SCALED_LOOKBACKS
        )
        for lookback, skip_days, horizon_name, volatility_scaled in variants:
            for direction in ("momentum", "reversal"):
                candidate_id = f"{hypothesis.hypothesis_id}_py_close_{direction}_{horizon_name}"
                candidates.append(
                    AlphaCandidate(
                        candidate_id=candidate_id,
                        paper_id=paper_id,
                        hypothesis_id=hypothesis.hypothesis_id,
                        expression=_close_momentum_code(
                            lookback,
                            direction=direction,
                            skip_days=skip_days,
                            volatility_scaled=volatility_scaled,
                        ),
                        language="PYTHON",
                        region=region,
                        universe=universe,
                        delay=delay,
                        neutralization=neutralization,
                        lookback=lookback + skip_days,
                        category=hypothesis.category,
                        parent_candidate_id=hypothesis.hypothesis_id,
                        provenance=[*hypothesis.provenance, PROXY_PROVENANCE],
                    )
                )
    if any(token in category for token in ("multi-horizon", "feature combination", "machine-learning")):
        candidates.append(
            AlphaCandidate(
                candidate_id=f"{hypothesis.hypothesis_id}_py_multi_horizon",
                paper_id=paper_id,
                hypothesis_id=hypothesis.hypothesis_id,
                expression=_multi_horizon_code((5, 20, 60, 120, 260)),
                language="PYTHON",
                region=region,
                universe=universe,
                delay=delay,
                neutralization=neutralization,
                lookback=260,
                category=hypothesis.category,
                parent_candidate_id=hypothesis.hypothesis_id,
                provenance=[*hypothesis.provenance, PROXY_PROVENANCE],
            )
        )
    return candidates
