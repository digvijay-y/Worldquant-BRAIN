# WorldQuant BRAIN Alpha Research Context

This file is a compact working context derived from the saved documentation snapshots in this directory. It is intended to help agents start research consistently; the source articles remain authoritative for details.

## Core loop

Form a thesis → inspect fields and coverage → choose a narrow expression/settings variant → deduplicate against prior simulations → simulate with quota-aware API handling → inspect full metrics and robustness tests → record the result → refine one factor at a time.

## Research economy

- Every successful simulation counts, including duplicates, existing Alphas, and child simulations from multi-simulations.
- Hash the canonical full Alpha configuration with stable key ordering. Cache at least the hash, Alpha ID, and creation time; skip an exact cache hit.
- Monitor `X-Ratelimit-Limit`, `X-Ratelimit-Remaining`, and `X-Ratelimit-Reset`. Prefer a small initial batch (about 10–50) and expand only when the search space shows evidence of signal.
- Use field coverage, date coverage, description, Alpha count, and user count to prioritize fields. Avoid technical identifiers and redundant field families in the first pass.

## API/ACE checklist

- Authenticate with a persistent session and keep credentials outside the repository.
- Submit the full simulation payload to `/simulations`; follow `Location` and honor `Retry-After` until complete.
- Retrieve `/alphas/<alpha_id>` and relevant record sets such as `/alphas/<alpha_id>/recordsets/pnl`.
- Reuse `ace_lib.py`, `helpful_functions.py`, and `how_to_use.ipynb` patterns. Handle biometric authentication, HTTP errors, and rate limits explicitly.

## Python Alpha contract

```python
@alpha(data=["field_a"], store=[])
def my_alpha(data, store) -> npt.NDArray[np.float32]:
    signal = ...  # one value per instrument
    return signal.astype(np.float32)
```

- The function is called once per time step; arrays are `[lookback_window, n_instruments]`, with today at `[-1]`.
- Warm-up windows can be shorter than the requested lookback. Guard explicit back-indexes.
- `data.universe` is implicit, integer-valued, and should be used to mask current in-universe instruments; do not list it in `data`.
- Inputs are read-only. Copy before mutation.
- Convert integer missing-value sentinels to `NaN` before calculations.
- Keep the module self-contained; local imports/helpers are unavailable in the simulation environment.
- `BrainCache` is for simulation reuse; `get_data_frame()` is for exploration. Recreate the cache when simulation parameters change.

## Metrics and interpretation

- Prefer consistent performance over isolated return. Review return, Sharpe, IR, fitness, turnover, margin, PnL, drawdown, long/short counts, self-correlation, and PnL curve stability.
- BRAIN documents fitness as a function of Sharpe, absolute returns, and turnover; reducing turnover can improve fitness but may change the signal.
- Check weight concentration and whether the signal works in the relevant smaller/more-liquid sub-universe.
- Use train/test periods to reduce overfitting; hidden/semi-out-of-sample performance is validation, not a tuning target.
- Match PnL realization horizon to the thesis. Momentum/news signals are expected to realize faster; fundamental signals may take longer. For high-turnover eligibility, the saved article describes turnover above 20% together with realization horizon below 20 days or a high-TVR return condition.

## Submission gate

Before submission, consult the current saved criteria article and verify applicable thresholds for the chosen delay, region, universe, and Alpha type. The documented checks include fitness, Sharpe, turnover bounds, maximum single-stock weight, sub-universe Sharpe, self-correlation, and special Alpha-type/region rules. Treat the snapshot as guidance rather than a promise of current platform policy.

## Source map

- API and remote simulation: `BRAIN API _ WorldQuant BRAIN.htm`
- ACE package: `Documentation for ACE API Library [Gold] _ WorldQuant BRAIN.htm`
- Duplicate prevention and quota: `How can you avoid duplicate simulations_ _ WorldQuant BRAIN.htm`; `❗Understanding simulation limits _ WorldQuant BRAIN.htm`
- Python contract: `Brain Python Alphas _ WorldQuant BRAIN.htm`
- Fast Expression translation: `How to translate Fast Expression Alpha into Python Alpha _ WorldQuant BRAIN.htm`
- Operators: `WorldQuant BRAIN.htm`
- Metrics: `Parameters in the Simulation results _ WorldQuant BRAIN.htm`
- Submission and robustness: `Clear these tests before submitting an Alpha _ WorldQuant BRAIN.htm`; `How to pass the Sub-universe test_ 🥈 _ WorldQuant BRAIN.htm`
- Realization horizon: `Understanding PnL Realization Horizon _ WorldQuant BRAIN.htm`
