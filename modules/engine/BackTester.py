import pandas as pd
import os
import pickle
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from modules.engine_utils.backtesting import calc_pnl, benchmark_pnl
from modules.engine_utils.render_portfolio_report import render_portfolio_report

class BackTester(ABC):
    """
    Abstract base class for systematic trading strategies.

    name : str
        Human-readable identifier for the strategy instance (used in paths/logs).
    data : object
        Data container exposing at least ``.prices`` (DataFrame). Optional attributes
        like ``.bid_offer`` and ``.refresh()`` are supported if present.
    cfg : object, optional
        Configuration object (e.g., YACS ``CfgNode``). If provided, ``cfg.OUTPUT.ROOT``
        is used as the base results directory.
    assets : list[str] or None, optional
        Subset of tradables to include. If ``None``, all columns in ``data.prices`` are used.
    start_date, end_date : str or pandas-compatible date, optional
        Backtest window bounds used to slice the price/bid-offer data.
    logger : logging.Logger, optional
        Existing logger to attach. If ``None``, a default logger is created.
    log_dir : str or pathlib.Path, optional
        Directory for log files. Defaults to the per-run ``logs`` directory.

    Notes
    -----
    This constructor also:
      * creates a timestamped result tree via :meth:`_make_run_dirs`;
      * initializes ``self.logger`` via :meth:`_default_logger` if needed; and
      * prepares a curated list of picklable attributes in ``self._picklable_attrs``.

    **Lifecycle**
        1. Initialize:
            Initialize the strategy with a :class:`DataLoader` plus any required
            **configuration and metadata**: optional **asset universe** (subset of columns),
            **sample date bounds**, and **strategy-specific parameters** (e.g., ``cfg``,
            hyperparameters, risk limits, execution assumptions).
        

        2. :meth:`get_target_holdings` — **core strategy logic lives here**. 
            It computes a time-indexed matrix (one column per asset). The matrix entries are the
            **intended targets** and may be expressed either as **asset weights** (e.g., sum
            to 1) or as **units** (e.g., contracts/shares).

        3. :meth:`run` performs the **backtest**: 
            it calls ``calc_pnl`` to transform targets into **realized portfolio returns/PnL**. 
            The realized series is stored on ``self.portfolio``,
            and the pre-execution targets are stored on
            ``self.portfolio.target_holdings``.

        4. **Portfolio analytics & reporting**: 
            :meth:`portfolio_report` generate performance analytics and risk diagnostics
            (e.g., cumulative return/PnL, drawdowns, turnover, factor exposures),
            saving artifacts to the provided paths.


    **Flow (conceptual)**

    .. code-block:: text

        DataLoader
           │
           ├── prices (DataFrame) ─────┐
           └── bid_offer (DataFrame?)  │
                                       ▼
        Strategy.get_target_holdings(prices, **kwargs)
                   │
                   └── target_holdings (weights by asset, over time)
                                       │  (optional execution lag)
                                       ▼
                           calc_pnl(target_holdings, prices, bid_offer)
                                       │
                                       └── portfolio (realized P&L / returns)
                                                    │
                                                    ├── portfolio_report()
                                                    
    """
    ### CORE METHODS ###
    def __init__(self, name, data, cfg=None, assets=None, start_date=None, end_date=None,
                 logger=None, log_dir=None):
        self.name = name
        self.data = data
        self.cfg = cfg
        self.start_date = start_date
        self.end_date = end_date
        self.set_tradeables(assets)
        self.paths = self._make_run_dirs(self.name) # Create run directories (cfg or fallback)
        log_dir = log_dir or self.paths["logs"]
        self.logger = logger or self._default_logger(log_dir=log_dir)
        self.portfolio = None
        self._picklable_attrs = [
            "_picklable_attrs", "name", "data", "assets", "start_date", "end_date", "portfolio", "cfg", "paths"
        ]
        
    def set_tradeables(self, assets):
        """
        Set the list of tradeables used by the engine.

        Args:
            assets (list[str] | None): Asset identifiers. If None, uses all columns in ``data.price``.
        """
        if assets is None:
            self.assets = list(self.data.prices.columns)
        else:
            self.assets = assets

    @abstractmethod
    def get_target_holdings(self, **kwargs):
        """
        Compute the target holdings for each asset over time.

        Args:
            **kwargs: Optional keyword arguments consumed by the trading logic.

        Returns:
            pd.DataFrame: Time-indexed target holdings with one column per asset.

        Raises:
            NotImplementedError: If not implemented in a subclass.
        """
        raise NotImplementedError
    
    def run(self, lag=0, **kwargs):
        """
        Run a backtest over the sample period and populate ``self.portfolio``.

        Args:
            lag (int, optional): Lag to be applied to the target holdings.
            **kwargs: Optional keyword arguments consumed by the trading logic.

        Returns:
            None
        """
        target_holdings = self.get_target_holdings(**kwargs)
        prices = self.data.prices.loc[self.start_date:self.end_date]
        try:
            bid_offer = self.data.bid_offer.loc[self.start_date:self.end_date, self.assets]
        except:
            bid_offer = None
        self.portfolio = calc_pnl(target_holdings, prices, bid_offer, lag=lag)
        self.portfolio.target_holdings = target_holdings

    def portfolio_report(self, filepath=None, **kwargs):
        """
        Generate and save portfolio-level performance reports.

        This method provides a unified wrapper around strategy-specific reporting.
        It validates that a portfolio exists, resolves the output directory, and
        then delegates rendering to :meth:`_render_portfolio_report`.

        Parameters
        ----------
        filepath : str or pathlib.Path, optional
            Directory in which to save report artifacts. If omitted, defaults to
            ``self.paths["portfolio_report"]``.
        **kwargs
            Additional keyword arguments passed through to the subclass renderer.

        Returns
        -------
        dict[str, str] | str | None
            Artifact path(s) as returned by the subclass.

        Raises
        ------
        RuntimeError
            If ``self.portfolio`` is ``None`` (the strategy has not been run).

        Notes
        -----
        Workflow:
        - Validate that a portfolio exists.
        - Create the output directory if needed.
        - Delegate rendering to the subclass implementation.
        - Log the save location for traceability.
        """
        if self.portfolio is None:
            raise RuntimeError("Portfolio is empty. Run the strategy first.")
        save_dir = filepath or self.paths["portfolio_report"]
        os.makedirs(save_dir, exist_ok=True)
        artifacts = render_portfolio_report(self, save_dir=Path(save_dir), **kwargs)
        self.logger.info(f"Portfolio report saved at: {save_dir}")
        return artifacts
    
    ### HANDLING DIRS, PICKLING, LOGGING ###
    def _resolve_base_output_dir(self):
        """
        Infer the base results directory from the configuration.

        Returns
        -------
        str or pathlib.Path or None
            The value of ``cfg.OUTPUT.ROOT`` if available; otherwise ``None``.

        See Also
        --------
        _make_run_dirs : Uses this path to create a timestamped run folder.
        """
        if self.cfg is None:
            return None
        output = getattr(self.cfg, "OUTPUT", None)
        if output is None:
            return None
        return getattr(output, "ROOT", None)

    def _make_run_dirs(self, run_name):
        """
        Create a timestamped results directory tree.

        The following subfolders are created under a base
        <results_root>/<run_name>/<YYYYMMDD_HHMMSS>/{pickled,portfolio_report,logs}

        * ``pickled`` — for serialized objects;
        * ``portfolio_report`` — for figures/analytics;
        * ``logs`` — for log files.

        Parameters
        ----------
        run_name : str
            Name used as the folder prefix.

        Returns
        -------
        dict
            Mapping with keys ``{"base", "pickles", "portfolio_report", "logs"}``
            and ``pathlib.Path`` values.

        Notes
        -----
        If no config is provided, the results root defaults to ``"./results"``.
        """
        results_root = self._resolve_base_output_dir() or Path("./results")
        results_root = Path(results_root)
        strategy_root = results_root / run_name
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = strategy_root / ts
        pickles = base / "pickled"
        portfolio_report = base / "portfolio_report"
        logs = base / "logs"
        for d in (base, pickles, portfolio_report, logs):
            d.mkdir(parents=True, exist_ok=True)
        return {
            "base": base,
            "pickles": pickles,
            "portfolio_report": portfolio_report,
            "logs": logs,
        }

    def __getstate__(self):
        """
        Return a curated, pickle-safe state.

        Returns
        -------
        dict
            Dictionary containing only attributes listed in ``self._picklable_attrs``.

        Notes
        -----
        This keeps the serialized object compact and avoids non-serializable members
        (e.g., loggers).
        """
        return {attr: getattr(self, attr, None) for attr in self._picklable_attrs}

    def __setstate__(self, state):
        """
        Restore the object from a previously pickled state.

        This method reinstates attributes from the serialized ``state`` dictionary
        and ensures that the restored object is immediately operational by
        reinitializing missing directories, configuration, and logging.

        Parameters
        ----------
        state : dict
            The state dictionary produced by :meth:`__getstate__`.

        Notes
        -----
        Upon restoration, the method ensures:
        - **Configuration safety:** If ``cfg`` is missing, it defaults to ``None``.
        - **Directory integrity:** If ``paths`` is missing, malformed, or incomplete,
        a fresh run directory structure is created using :meth:`_make_run_dirs`.
        - **Logging continuity:** If ``logger`` is absent, a new default logger is
        attached pointing to the restored or recreated ``logs`` directory.
        - **Traceability:** A log entry confirms that the strategy was restored
        and specifies the new or reused run directory.
        """
        for attr, value in state.items():
            setattr(self, attr, value)

        # Ensure cfg attribute exists
        if not hasattr(self, "cfg"):
            self.cfg = None

        # Ensure paths exist and are usable
        required_keys = ("base", "pickles", "portfolio_report", "logs")
        needs_paths = (
            not hasattr(self, "paths")
            or self.paths is None
            or not isinstance(self.paths, dict)
            or any(k not in self.paths for k in required_keys)
        )

        if needs_paths:
            # If we don’t have a proper paths dict, fall back to fresh run dirs
            self.paths = self._make_run_dirs(self.name)
        else:
            # Re-create any missing folders in the existing run dir
            from pathlib import Path
            for k in required_keys:
                Path(self.paths[k]).mkdir(parents=True, exist_ok=True)

        # Ensure logger exists, attach file handler to the existing logs dir
        if not hasattr(self, "logger") or self.logger is None:
            self.logger = self._default_logger(log_dir=self.paths["logs"])

        # Optional: log that we restored state (now that logger exists)
        try:
            self.logger.info(f"Restored strategy state from pickle into run dir: {self.paths['base']}")
        except Exception:
            pass

    def get_state(self):
        """
        Convenience helper to inspect the pickled state.

        Returns
        -------
        dict
            The same mapping that :meth:`__getstate__` would serialize.
        """
        return self.__getstate__()

    def save(self, save_dir=None, name=None, *, add_timestamp= True):
        """
        Persist the current strategy instance to disk using Python's highest pickle protocol.

        This method serializes the object into a `.pkl` file and ensures that its configuration
        is logged before saving. It can optionally append a timestamp to the filename to prevent
        overwriting previous runs.

        Parameters
        ----------
        save_dir : str or pathlib.Path, optional
            Directory where the pickled file should be saved.  
            Defaults to the per-run ``pickles`` directory under ``self.paths``.
        name : str, optional
            Custom file stem for the pickle file.  
            Defaults to ``self.name`` if not provided.
        add_timestamp : bool, default True
            Whether to append a ``_YYYYMMDD_HHMMSS`` timestamp to the filename to ensure
            uniqueness across multiple saves.

        Returns
        -------
        str
            Absolute path to the saved pickle file.

        Notes
        -----
        - A configuration snapshot is logged (via :meth:`_log_config_snapshot`) before serialization.
        - The logger remains active and is **not** serialized; it will be reattached upon loading.
        - Pickled attributes are defined by ``self._picklable_attrs``.
        """
        self._log_config_snapshot(reason="on_save")

        name = name or self.name
        save_dir = save_dir or self.paths["pickles"]
        os.makedirs(save_dir, exist_ok=True)

        # Append timestamp if requested
        if add_timestamp:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{name}_{ts}.pkl"
        else:
            filename = f"{name}.pkl"

        filepath = Path(save_dir) / filename
        with open(filepath, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

        self.logger.info(f"Saved strategy to {filepath}")
        return str(filepath)

    @classmethod
    def load(cls, filepath, logger=None, log_dir=None, *, log_config_on_load= False):
        """
        Load a previously pickled BackTester object from disk.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to the pickled BackTester object file.

        Returns
        -------
        BackTester
            A reloaded BackTester instance, restored with its full state
            (including configuration, data, and results).

        Notes
        -----
        - The method assumes that the object was saved via :meth:`BackTester.save`.
        - Only standard Python pickle protocol is used.
        - Compatible with previously stored results in the same directory structure.
        """

        with open(filepath, "rb") as f:
            obj = pickle.load(f)

        if not isinstance(obj, BackTester):
            raise TypeError(f"Loaded object is {type(obj)}, expected BackTester subclass.")

        effective_log_dir = log_dir
        if effective_log_dir is None and hasattr(obj, "paths") and obj.paths and "logs" in obj.paths:
            effective_log_dir = obj.paths["logs"]

        if logger:
            obj.logger = logger
        elif not hasattr(obj, "logger") or obj.logger is None:
            obj.logger = obj._default_logger(log_dir=effective_log_dir)

        if not hasattr(obj, "cfg"):
            obj.cfg = None

        obj.logger.info(f"Loaded strategy from {filepath}. Using run dir: {obj.paths['base']}")

        # Only log config if explicitly requested
        if log_config_on_load:
            obj._log_config_snapshot(reason="on_load")

        return obj
    
    def _config_as_text(self):
        """
        Render the current configuration as human-readable text.

        Returns
        -------
        str
            A string representation based on the first available of:
            ``cfg.dump()``, ``pprint(cfg.to_dict())``, or ``repr(cfg)``.
        """
        if self.cfg is None:
            return "CFG: None"
        try:
            # yacs CfgNode usually has .dump() -> YAML string
            if hasattr(self.cfg, "dump") and callable(self.cfg.dump):
                return self.cfg.dump()
        except Exception:
            pass
        try:
            if hasattr(self.cfg, "to_dict") and callable(self.cfg.to_dict):
                from pprint import pformat
                return pformat(self.cfg.to_dict(), width=120, compact=False)
        except Exception:
            pass
        # last resort
        return repr(self.cfg)

    def _log_config_snapshot(self, reason="on_save"):
        """
        Emit a clearly delimited configuration snapshot to the logger.

        Parameters
        ----------
        reason : str, optional
            Short tag indicating why/when the snapshot is taken
            (e.g., ``"on_save"``, ``"pre_run"``, ``"post_run"``).

        Notes
        -----
        Failures to log the snapshot are caught and downgraded to warnings to avoid
        interrupting the workflow.
        """
        try:
            self.logger.info(f"===== CONFIG SNAPSHOT ({reason}) START =====")
            self.logger.info("\n" + self._config_as_text())
            self.logger.info(f"===== CONFIG SNAPSHOT ({reason}) END =====")
        except Exception as e:
            self.logger.warning(f"Failed to log config snapshot ({reason}): {e}")

    @staticmethod
    def _default_logger(log_dir=None):
        """
        Build or return a reusable process-level logger.

        Parameters
        ----------
        log_dir : str or pathlib.Path or None, optional
            If provided, a file handler is added that writes to ``<log_dir>/run.log``.
            The directory is created if it does not exist.

        Returns
        -------
        logging.Logger
            A logger named ``"back_tester_logger"`` configured at ``INFO`` level with a
            stream handler (always) and an optional file handler.

        Notes
        -----
        The same named logger is returned across calls; additional handlers are only
        attached once.
        """
        logger = logging.getLogger("back_tester_logger")
        if not logger.handlers:
            logger.setLevel(logging.INFO)
            fmt = logging.Formatter(
                "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )
            sh = logging.StreamHandler()
            sh.setFormatter(fmt)
            logger.addHandler(sh)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
                fh = logging.FileHandler(Path(log_dir) / "run.log")
                fh.setFormatter(fmt)
                logger.addHandler(fh)
        return logger