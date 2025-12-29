from collections import OrderedDict
import pandas as pd
import numpy as np

class AttrDict(dict):
    """
    A lightweight dictionary that supports attribute-style access.
    """
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)
    def __setattr__(self, name, value):
        self[name] = value
    def __delattr__(self, name):
        del self[name]


def agg_va_dict(va_dict):
    """
    Column-wise aggregate value-added (PnL) DataFrames across assets into a single
    portfolio-level DataFrame for each signal/key.

    Parameters
    ----------
    va_dict : dict[str, pandas.DataFrame]
        Mapping of signal name -> value-added by asset (time × assets), typically
        produced inside :func:`calc_pnl`.

    Returns
    -------
    pandas.DataFrame
        DataFrame whose columns are the keys of ``va_dict`` and whose rows are
        the time index; each cell is the **sum across assets** for that date/key.

    Notes
    -----
    This is a convenience reducer that assumes **additivity across assets** for
    value-added (currency PnL). The input DataFrames must share the same time index.
    """
    df = pd.DataFrame({signal: va.sum(axis=1) for signal, va in va_dict.items()})
    df.index.name = None
    return df

# Strategy PnL calculation
def calc_pnl(
    signals_dict,
    prices,
    bid_offer=None,
    lag=0,
    leverage_factors=None,
    dropna=False,
    freq=None,
    ):
    r"""
    Turn **asset units** (not weights) through time into **realized portfolio PnL**.

    This function expects *units* (e.g., shares, contracts) for each asset over time.
    If you start from portfolio **weights**, convert them first with
    :func:`portfolio_weights_to_units`.

    For each signal (key) provided, the function applies an optional execution
    ``lag``, aligns to the price index, and computes **gross** value-added in
    currency units. If bid–offer spreads are supplied, it also computes **net**
    value-added after a simple transaction-cost model based on turnover in units.

    Definitions
    -----------
    Let :math:`h_{i,t}` be the **units** of asset :math:`i` held at time :math:`t`,
    and :math:`P_{i,t}` its price.

    Holdings with lag:

    .. math::

        h_{i,t} = \tilde{h}_{i,t-\tau} \times \lambda_{i,t}

    Gross PnL (value-added):

    .. math::

        \mathrm{VA}^{\text{gross}}_t = \sum_i h_{i,t-1} \cdot (P_{i,t} - P_{i,t-1})

    Transaction costs (half-spread × turnover in **units**):

    .. math::

        \mathrm{TC}_t = \sum_i |h_{i,t} - h_{i,t-1}| \cdot 0.5 \cdot \mathrm{spread}_{i,t}

    Net PnL:

    .. math::

        \mathrm{VA}^{\text{net}}_t = \mathrm{VA}^{\text{gross}}_t - \mathrm{TC}_t

    Parameters
    ----------
    signals_dict : dict[str, pandas.DataFrame] or pandas.DataFrame
        If a dict, a mapping of signal name → **units** (time × assets).
        If a single DataFrame, it is treated as one unnamed signal of **units**.
        Missing entries are treated as zero after lagging and forward-filled.
    prices : pandas.DataFrame
        Asset price levels (time × assets). Forward-filled; if ``dropna`` is True,
        rows with any missing price are dropped before PnL computation.
    bid_offer : pandas.DataFrame, optional
        Bid–offer *price* spread (time × assets). If provided, net PnL is computed
        using ``0.5 × spread × turnover_in_units`` per asset/date.
    lag : int, default 0
        Execution lag (rows) applied to the units series prior to PnL calculation.
    leverage_factors : pandas.DataFrame or pandas.Series, optional
        Per-asset multiplier(s) applied to units after lag (for notionals/contract sizes).
        Must be broadcastable to the (time × assets) shape.
    dropna : bool, default False
        If True, drop rows with any missing price prior to PnL; otherwise, prices
        are forward-filled and holdings are masked on missing-price rows.
    freq : str, optional
        Resample frequency for PnL aggregation (e.g., ``'M'``, ``'W-FRI'``). If given,
        value-added and transaction costs are summed within each period.

    Returns
    -------
    AttrDict
        Multiple-signal case:

        - ``va_gross`` : pandas.DataFrame  
          Gross portfolio value-added per signal (columns) over time (rows).

        - ``va_net`` : pandas.DataFrame, optional  
          Net portfolio value-added per signal (if ``bid_offer`` provided).

        - ``signals_dict`` : dict  
          The normalized (possibly lagged/scaled) **units** by signal.

        Single-signal case:

        - ``holdings`` : pandas.DataFrame  
          The aligned, forward-filled **units** used for PnL.

        - ``prices`` : pandas.DataFrame  
          The aligned price panel used for PnL.

        - ``va_gross_detail`` : pandas.DataFrame  
          Per-asset gross value-added (time × assets).

        - ``va_gross`` : pandas.Series  
          Gross portfolio value-added summed across assets.

        - ``va_net_detail`` : pandas.DataFrame, optional  
          Per-asset net value-added (if ``bid_offer`` provided).

        - ``va_net`` : pandas.Series, optional  
          Net portfolio value-added.

    Notes
    -----
    - Inputs are **units**, not weights. To start from weights, use
      :func:`portfolio_weights_to_units`.
    - Spreads are assumed to be **price** spreads (same unit as price).
    - Transaction costs are based on absolute turnover in **units** (L1 trading rule).
    - When ``freq`` is provided, both value-added and costs are **summed** within each
      period, preserving additivity in currency units.
    """
    # normalize input: allow a single DataFrame too
    multiple_signals = isinstance(signals_dict, (dict, OrderedDict))
    if not multiple_signals:
        signals_dict = {"signal": signals_dict}
    px = prices.copy()
    if dropna:
        px = px.dropna()
    px = px.ffill()
    va_gross_dict = {}
    if bid_offer is not None:
        va_net_dict = {}
    for name, sig in signals_dict.items():
        # target holdings (units)
        tgt = sig.fillna(0).shift(lag)
        if leverage_factors is not None:
            tgt = tgt * leverage_factors
        # align to price index; mask missing price rows if not dropping
        if dropna:
            holdings = tgt.reindex(px.index).ffill()
        else:
            holdings = tgt.reindex(px.index).ffill().mask(px.isna()).ffill()
        # gross value-added: units × price change (currency PnL)
        va_gross = holdings.shift(1) * px.diff()
        va_gross.index.name = None
        if freq is not None:
            va_gross = va_gross.resample(freq).sum()
        va_gross_dict[name] = va_gross
        # net PnL after costs (half-spread × turnover, spreads in price units)
        if bid_offer is not None:
            spreads = bid_offer.reindex(px.index).ffill()
            turnover_units = holdings.diff().abs()
            tcost = turnover_units * spreads * 0.5
            if freq is not None:
                tcost = tcost.resample(freq).sum()
            va_net = va_gross - tcost
            va_net.index.name = None
            va_net_dict[name] = va_net
    df_va_gross = agg_va_dict(va_gross_dict)
    if bid_offer is not None:
        df_va_net = agg_va_dict(va_net_dict)
    # prepare result
    res = AttrDict()
    if multiple_signals:
        res.signals_dict = signals_dict
        res.va_gross = df_va_gross.squeeze() if df_va_gross.shape[1] == 1 else df_va_gross
        if bid_offer is not None:
            res.va_net = df_va_net.squeeze() if df_va_net.shape[1] == 1 else df_va_net
    else:
        res.holdings = holdings
        res.prices = px
        res.va_gross_detail = next(iter(va_gross_dict.values()))
        res.va_gross = df_va_gross.iloc[:, 0].rename("va_gross")
        if bid_offer is not None:
            res.va_net_detail = next(iter(va_net_dict.values()))
            res.va_net = df_va_net.iloc[:, 0].rename("va_net")
    return res

#  Benchmark PnL helper: This might be redundant. Someone please check whether calc_pnl can be used instead.
def benchmark_pnl(prices, bench_name, index_like, initial_capital, logger=None):
    """
    Compute a buy-and-hold benchmark PnL aligned to a given date index.

    Parameters
    ----------
    prices : pandas.DataFrame
        Panel of price levels (time × assets) that includes the benchmark column.
    bench_name : str
        Column name in ``prices`` to use as the benchmark.
    index_like : pandas.Index
        Target DatetimeIndex to align the benchmark PnL series to.
    initial_capital : float
        Starting portfolio value to size the benchmark position.
    logger : logging.Logger or None
        Optional logger to emit warnings instead of raising.

    Returns
    -------
    (pnl, cum_pnl) : tuple[pandas.Series or None, pandas.Series or None]
        If successful, returns the 1-period benchmark PnL and its cumulative sum,
        both aligned to ``index_like``. Returns ``(None, None)`` on failure.
    """
    try:
        px = prices.loc[index_like.min(): index_like.max()]
        if bench_name in px.columns:
            bench_px = px[bench_name].dropna()
            if bench_px.empty:
                return None, None
            units = float(initial_capital) / float(bench_px.iloc[0])
            bench_pnl = (units * bench_px.diff()).reindex(index_like).fillna(0.0)
            return bench_pnl, bench_pnl.cumsum()
        else:
            if logger:
                logger.warning(f"Benchmark '{bench_name}' not found in prices; skipping benchmark plot.")
    except Exception as e:
        if logger:
            logger.warning(f"Failed to compute benchmark '{bench_name}': {e}")
    return None, None


def portfolio_weights_to_units(
    weights,
    prices,
    *,
    start=None,
    end=None,
    initial_capital=1000,
    carry_forward_when_no_weights= True,
    ):
    """
    Convert **portfolio weights** to **asset units** while letting portfolio value evolve
    through time (mark-to-market before each rebalance).

    The function first slices the input to ``[start:end]`` (if provided) to avoid any
    pre-window compounding, aligns weights and prices on the intersection of their
    indices, and then iterates forward:

      1) Compute current portfolio value by marking previous units to current prices.
      2) If the current weight row is **all zeros (after NaNs→0)**:
         - If ``carry_forward_when_no_weights`` is True, **keep previous units** (hold).
         - Otherwise, **liquidate** (set units to zero; cash implicitly held).
      3) If the current weight row contains any non-zero weights, rebalance to:
         ``units_t = weights_t * portfolio_value_pre / prices_t``.

    Parameters
    ----------
    weights : pandas.DataFrame
        Target **weights** (time × assets). NaNs are treated as zeros.
    prices : pandas.DataFrame
        Asset prices (time × assets). Forward-filled before use.
    start, end : str or pandas.Timestamp, optional
        Optional inclusive bounds for slicing the inputs before conversion.
    initial_capital : float, default 1000
        Initial portfolio value used to compute the first set of units if the first
        weight row is not all zero.
    carry_forward_when_no_weights : bool, default True
        Behavior when the current weight row is **all zeros** (after NaNs→0):
        - True  → **carry forward** previous units (hold positions).
        - False → **set units to zero** (go flat / to cash).

    Returns
    -------
    pandas.DataFrame
        Units (time × assets) corresponding to the provided weight schedule.

    Notes
    -----
    - This routine **does not** apply transaction costs; it only maps weights to units.
      Use :func:`calc_pnl` next to compute realized PnL from units.
    - NaN weights are converted to zero prior to evaluation of the "all-zero" condition.
    - Prices are forward-filled; ensure any structural missingness is handled upstream.
    """
    if start is not None or end is not None:
        weights = weights.loc[start:end]
        prices = prices.loc[start:end]

    w, px = weights.align(prices, join="inner", axis=0)
    w = w.fillna(0.0).astype(float)
    px = px.ffill()
    T, N = w.shape
    units = pd.DataFrame(0.0, index=w.index, columns=w.columns)

    def _is_all_zero(row: pd.Series, tol: float = 1e-12) -> bool:
        return float(np.nansum(np.abs(row.values))) < tol

    w0, p0 = w.iloc[0], px.iloc[0]
    if _is_all_zero(w0):
        u_prev = pd.Series(0.0, index=w.columns)
        V_cash = float(initial_capital)
    else:
        u_prev = (w0 * float(initial_capital)) / p0
        u_prev = u_prev.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        V_cash = float((u_prev * p0).sum())
    units.iloc[0] = u_prev

    for t in range(1, T):
        wt, pt = w.iloc[t], px.iloc[t]
        V_mm = float((u_prev * pt).sum())
        V_pre = V_mm if V_mm > 0 else V_cash

        if _is_all_zero(wt):
            if carry_forward_when_no_weights:
                u_t = u_prev.copy()
                V_cash = V_mm if V_mm > 0 else V_cash
            else:
                u_t = pd.Series(0.0, index=w.columns)
                # keep V_cash unchanged
        else:
            u_t = (wt * V_pre) / pt
            u_t = u_t.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            V_cash = float((u_t * pt).sum())

        units.iloc[t] = u_t
        u_prev = u_t

    return units
