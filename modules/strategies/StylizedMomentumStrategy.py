import numpy as np
from modules.engine.BackTester import BackTester
from modules.engine_utils.backtesting import portfolio_weights_to_units

class StylizedMomentumStrategy(BackTester): 
    """
    Cross-sectional **momentum trading strategy** implemented as a subclass of
    :class:`BackTester`.

    This class operationalizes a stylized momentum model that selects assets with
    high recent performance and constructs daily long-only portfolios under a
    configurable weighting scheme. It serves both as a research template and as a
    reference strategy for the backtesting framework.

    Core Steps
    -----------

    1. Compute historical log returns to obtain **momentum signals** over a lookback
       window (e.g., 6–12 months), lagged by one day to avoid look-ahead bias.
    2. Rank assets cross-sectionally and select those within configured quantile
       bounds (e.g., 60th–90th percentile).
    3. Apply portfolio weighting:

       - ``equal_weighted`` → equal exposure to each selected asset.
       - ``inverse_volatility`` → risk-scaled weights inversely proportional to
         forecast volatility.
    4. Convert weights into **asset units** using
       :func:`portfolio_weights_to_units`, simulating a mark-to-market rebalance
       process.
    5. Pass the resulting holdings to :func:`calc_pnl` for realized PnL computation
       and performance evaluation.

    Configuration Parameters
    ------------------------
    Defined under ``cfg.STRAT`` (YAML):
        - ``LOOKBACK_WINDOW`` : int  
          Lookback period in months (converted internally to trading days).
        - ``LOWER_QUANTILE`` / ``UPPER_QUANTILE`` : float  
          Quantile thresholds for long selection.
        - ``WEIGHTING_SCHEME`` : str  
          One of {"equal_weighted", "inverse_volatility"}.
        - ``INITIAL_CAPITAL`` : float  
          Starting portfolio capital.
        - ``BENCHMARK`` : str, optional  
          Name of benchmark asset to compare NAV performance.

    Attributes
    ----------
    portfolio : AttrDict or None
        Populated after :meth:`run`; contains realized portfolio PnL and holdings.
    paths : dict[str, pathlib.Path]
        Run-specific directories for pickles, logs, and portfolio reports.
    logger : logging.Logger
        Strategy-specific logger with file and console handlers.

    Notes
    -----
    - Fully configuration-driven and reproducible; integrates directly with the `BackTester` ecosystem.
    - Designed for pedagogical clarity rather than production optimization.
    """

    def __init__(self, name, data, cfg, assets=None, start_date=None, end_date=None, logger=None, log_dir=None):
        super().__init__(name, data, cfg=cfg, assets=assets, start_date=start_date, end_date=end_date,
                         logger=logger, log_dir=log_dir)
        
    def _compute_momentum_signals(self, daily_returns):
        """
        Compute binary cross-sectional **momentum signals** based on past cumulative returns.

        For each date ``t`` and asset ``i``:
        - Compute the past L-month (~L×22 trading days) *log return* with a 1-day lag
            to avoid look-ahead bias.
        - Determine the cross-sectional quantiles across all assets.
        - Mark assets whose momentum lies between ``LOWER_QUANTILE`` and ``UPPER_QUANTILE``
            as **selected (1)**; others as **unselected (0)**.

        Parameters
        ----------
        daily_returns : pandas.DataFrame
            Daily simple returns of assets (time × assets).

        Returns
        -------
        pandas.DataFrame
            Binary signal matrix (0/1) indexed by date and asset.

        Raises
        ------
        ValueError
            If quantile thresholds violate ``0 ≤ LOWER < UPPER ≤ 1``.

        """
        lookback = int(self.cfg.STRAT.LOOKBACK_WINDOW) * 22
        mom = (
            np.log1p(daily_returns)
            .rolling(window=lookback, min_periods=lookback)
            .sum()
            .shift(1)
        )
        q_low  = float(getattr(self.cfg.STRAT, "LOWER_QUANTILE", 0.60))
        q_high = float(getattr(self.cfg.STRAT, "UPPER_QUANTILE", 0.90))
        if not (0.0 <= q_low < q_high <= 1.0):
            raise ValueError(f"Quantiles must satisfy 0 ≤ LOWER < UPPER ≤ 1 (got {q_low}, {q_high}).")
        low_band  = mom.quantile(q_low,  axis=1)
        high_band = mom.quantile(q_high, axis=1)
        in_band = mom.ge(low_band, axis=0) & mom.le(high_band, axis=0)
        return in_band.astype("Int8").fillna(0)

    def _compute_one_day_ahead_ewma_vol(self, daily_returns):
        r"""
        Compute a **one-day-ahead EWMA volatility forecast** per asset (no look-ahead).

        Uses the variance updating equation:

        .. math::
            \sigma^2_{t|t-1} = (1 - \lambda) r_{t-1}^2 + \lambda \sigma^2_{t-1|t-2}

        and shifts the resulting volatility series by one day to ensure all forecasts
        are strictly backward-looking.
        """
        lam = float(getattr(self.cfg.STRAT, "EWMA_LAMBDA", 0.94))
        alpha = 1.0 - lam
        ewma_var_t = daily_returns.pow(2).ewm(alpha=alpha, adjust=False).mean()
        return np.sqrt(ewma_var_t.shift(1))  

    def _construct_weights_equal(self, signals):
        """
        Construct **equal-weighted portfolio weights** among selected assets.

        Each day's active positions (``signals == 1``) are given identical weights,
        normalized such that the sum of weights per day equals 1.

        Parameters
        ----------
        signals : pandas.DataFrame
            Binary (0/1) selection matrix from :meth:`_compute_momentum_signals`.

        Returns
        -------
        pandas.DataFrame
            Row-normalized portfolio weights (time × assets).
        """
        row_sum = signals.sum(axis=1).replace(0, np.nan)
        weights = signals.div(row_sum, axis=0).fillna(0.0)
        return weights.astype(float)

    def _construct_weights_inv_vol(self, signals, ewma_vol_one_day_ahead):
        """
        Construct **inverse-volatility portfolio weights** among selected assets.

        For each asset and date:
        - Compute raw weights :math:`w_{i,t} ∝ 1 / σ̂_{i,t|t-1}` using the one-day-ahead
            EWMA volatility forecast.
        - Apply the binary selection mask from ``signals``.
        - Normalize weights so that they sum to 1 across selected assets each day.

        Parameters
        ----------
        signals : pandas.DataFrame
            Binary (0/1) selection matrix indicating active assets.
        ewma_vol_one_day_ahead : pandas.DataFrame
            One-day-ahead EWMA volatility forecast (σ̂ₜ|ₜ₋₁) per asset.

        Returns
        -------
        pandas.DataFrame
            Inverse-volatility portfolio weights normalized across assets (time × assets).

        """
        safe_vol = ewma_vol_one_day_ahead.replace([0.0, np.inf, -np.inf], np.nan)
        inv_vol = 1.0 / safe_vol
        raw = (inv_vol * signals).where(np.isfinite(inv_vol), other=0.0)
        row_sum = raw.sum(axis=1).replace(0.0, np.nan)
        weights = raw.div(row_sum, axis=0).fillna(0.0)
        return weights.astype(float)

    def get_target_holdings(self, **kwargs):
        """
        Compute **target holdings (asset units)** based on cross-sectional momentum.

        Workflow
        --------
        1. Compute binary momentum signals via :meth:`_compute_momentum_signals`.

        2. Determine the weighting scheme from ``STRAT.WEIGHTING_SCHEME``:

        - ``'equal_weighted'`` or ``'ew'`` → equal weights
        - ``'inverse_volatility'``, ``'inv_vol'``, ``'inverse_vol'``, or ``'iv'`` → inverse-volatility weights

        3. Convert daily weights into **asset units** using
        :func:`portfolio_weights_to_units`, scaled by ``STRAT.INITIAL_CAPITAL``.

        Parameters
        ----------
        **kwargs
            Optional keyword arguments (currently unused).

        Returns
        -------
        pandas.DataFrame
            Target **units** (time × assets) over the backtest window.

        Raises
        ------
        ValueError
            If ``WEIGHTING_SCHEME`` is not recognized.

        Notes
        -----
        - All signals and volatilities are lagged appropriately to prevent look-ahead.
        - The output is sliced to ``[start_date:end_date]`` from the parent :class:`BackTester`.
        - The resulting DataFrame can be passed directly to :func:`calc_pnl`.
        """

        prices_full = self.data.prices
        daily_returns = prices_full.pct_change(fill_method=None)
        # 1) signals
        signals = self._compute_momentum_signals(daily_returns)
        # 2) portfolio construction scheme from config
        scheme = str(getattr(self.cfg.STRAT, "WEIGHTING_SCHEME", "inv_vol")).lower()
        if scheme in {"equal_weighted", "ew"}:
            daily_weights = self._construct_weights_equal(signals)
        elif scheme in {"inverse_volatility","inv_vol", "inverse_vol", "iv"}:
            ewma_vol_1d = self._compute_one_day_ahead_ewma_vol(daily_returns)
            daily_weights = self._construct_weights_inv_vol(signals, ewma_vol_1d)
        else:
            raise ValueError(
                f"Unknown WEIGHTING_SCHEME='{scheme}'. "
                "Use one of: 'equal_weighted', 'ew', 'inverse_volatility', 'inv_vol', 'inverse_vol', 'iv'."
            )
        # 3) weights → units 
        start, end = self.start_date, self.end_date
        daily_units = portfolio_weights_to_units(
            daily_weights,
            prices_full,
            start=start,
            end=end,
            initial_capital=self.cfg.STRAT.INITIAL_CAPITAL,
            carry_forward_when_no_weights=True,
        )
        return daily_units

    