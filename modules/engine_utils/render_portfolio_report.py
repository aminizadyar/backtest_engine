import pandas as pd
import numpy as np
import re
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.ticker import FuncFormatter


def render_portfolio_report(backtester, save_dir, **kwargs):
        # Save paths
        fig_path = save_dir / "cumulative_pnl.png"
        performance_statistics_txt = save_dir / "performance_statistics.txt"  

        # Helper formatters to keep text consistent everywhere
        def _pct(x):
            return "NA" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x:.2%}"

        def _num(x, nd=3):
            return "NA" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x:.{nd}f}"

        # Select PnL stream
        pnl = getattr(backtester.portfolio, "va_net", None)
        if pnl is None:
            pnl = getattr(backtester.portfolio, "va_gross")
        if isinstance(pnl, pd.DataFrame):
            pnl = pnl.iloc[:, 0]
        pnl = pnl.astype(float).fillna(0.0)

        initial_capital = float(getattr(backtester.cfg.STRAT, "INITIAL_CAPITAL", 1_000.0))
        cum_pnl = pnl.cumsum()
        equity = initial_capital + cum_pnl

        # --- Optional benchmark cumulative PnL line (buy & hold of cfg.STRAT.BENCHMARK) ---
        bench_name = getattr(getattr(backtester.cfg, "STRAT", object()), "BENCHMARK", None)
        bench_cum_pnl = None
        bench_pnl = None
        if bench_name:
            try:
                # Use the same window as the strategy PnL
                px = backtester.data.prices.loc[cum_pnl.index.min():cum_pnl.index.max()]
                if bench_name in px.columns:
                    bench_px = px[bench_name].dropna()
                    if not bench_px.empty:
                        bench_units = initial_capital / float(bench_px.iloc[0])
                        bench_pnl = (bench_units * bench_px.diff()).reindex(cum_pnl.index).fillna(0.0)
                        bench_cum_pnl = bench_pnl.cumsum()
                else:
                    try:
                        backtester.logger.warning(f"Benchmark '{bench_name}' not found in prices; skipping benchmark plot.")
                    except Exception:
                        pass
            except Exception as _e:
                try:
                    backtester.logger.warning(f"Failed to compute benchmark '{bench_name}': {_e}")
                except Exception:
                    pass

        # --- Benchmark stats (mirror main stats exactly) ---
        bench_stats = None
        if bench_cum_pnl is not None:
            try:
                bench_equity = initial_capital + bench_cum_pnl
                bench_V_prev = bench_equity.shift(1)
                bench_ret = (bench_pnl.reindex(bench_equity.index).fillna(0.0) /
                             bench_V_prev.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).dropna()

                ann_fac = 252
                mu_d_b = bench_ret.mean()
                vol_d_b = bench_ret.std(ddof=1)
                mu_ann_b = mu_d_b * ann_fac
                vol_ann_b = vol_d_b * np.sqrt(ann_fac)
                sharpe_b = (mu_d_b / vol_d_b) * np.sqrt(ann_fac) if vol_d_b > 0 else np.nan

                skew_d_b = bench_ret.skew()
                ex_kurt_d_b = bench_ret.kurt()  # Fisher (0 for normal)
                skew_ann_b = skew_d_b / np.sqrt(ann_fac)
                ex_kurt_ann_b = ex_kurt_d_b / ann_fac

                roll_max_b = bench_equity.cummax()
                dd_b = (bench_equity / roll_max_b) - 1.0
                max_dd_b = float(dd_b.min()) if not dd_b.empty else float("nan")
                curr_dd_b = float(dd_b.iloc[-1]) if not dd_b.empty else float("nan")

                md_start_b = md_end_b = None
                if not dd_b.empty and np.isfinite(max_dd_b):
                    trough_b = dd_b.idxmin()
                    peak_mask_b = (bench_equity.loc[:trough_b] == roll_max_b.loc[:trough_b])
                    if peak_mask_b.any():
                        md_start_b = peak_mask_b[peak_mask_b].index[-1]
                        md_end_b = trough_b

                bench_stats = {
                    "mu_ann": mu_ann_b,
                    "vol_ann": vol_ann_b,
                    "sharpe": sharpe_b,
                    "skew_ann": skew_ann_b,
                    "ex_kurt_ann": ex_kurt_ann_b,
                    "curr_dd": curr_dd_b,
                    "max_dd": max_dd_b,
                    "md_start": md_start_b,
                    "md_end": md_end_b,
                }
            except Exception as _e:
                try:
                    backtester.logger.warning(f"Failed to compute stats for benchmark '{bench_name}': {_e}")
                except Exception:
                    pass

        # --- Main strategy stats ---
        V_prev = equity.shift(1)
        ret = (pnl / V_prev.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).dropna()
        ann_fac = 252
        mu_d = ret.mean()
        vol_d = ret.std(ddof=1)
        mu_ann = mu_d * ann_fac
        vol_ann = vol_d * np.sqrt(ann_fac)
        sharpe = (mu_d / vol_d) * np.sqrt(ann_fac) if vol_d > 0 else np.nan
        skew_d = ret.skew()
        ex_kurt_d = ret.kurt()  # Fisher's definition (0 for normal)
        skew_ann = skew_d / np.sqrt(ann_fac)
        ex_kurt_ann = ex_kurt_d / ann_fac

        running_peak = equity.cummax()
        drawdown = (equity / running_peak) - 1.0
        max_dd = float(drawdown.min()) if not drawdown.empty else float("nan")
        curr_dd = float(drawdown.iloc[-1]) if not drawdown.empty else float("nan")

        # Identify the **maximum drawdown episode** (peak → trough)
        md_start = md_end = None
        if not drawdown.empty and np.isfinite(max_dd):
            trough = drawdown.idxmin()
            peak_mask = (equity.loc[:trough] == running_peak.loc[:trough])
            if peak_mask.any():
                md_start = peak_mask[peak_mask].index[-1]  # last peak before decline
                md_end = trough

        start_str = ret.index.min().strftime("%Y-%m-%d") if not ret.empty else "N/A"
        end_str = ret.index.max().strftime("%Y-%m-%d") if not ret.empty else "N/A"

        # --- Caption (same formatting for main & benchmark) ---
        nbsp = chr(160)
        thin = "\u2009"
        caption_main = (
            rf"$\mathbf{{Strategy}}${thin*7} — "
            f"Sharpe: {_num(sharpe)} | "
            f"Avg Ret: {_pct(mu_ann)} | Vol: {_pct(vol_ann)} | "
            f"Skew: {_num(skew_ann)} | ExKurt: {_num(ex_kurt_ann)} | "
            f"Curr DD: {_pct(curr_dd)} | Max DD: {_pct(max_dd)}"
        )
        if (md_start is not None) and (md_end is not None):
            caption_main += f" | Max DD Window: {md_start:%Y-%m-%d} → {md_end:%Y-%m-%d}"

        caption = f"Sample: {start_str} to {end_str}\n{caption_main}"

        if bench_stats is not None:
            caption_bench = (
                r"$\mathbf{Benchmark}$ — "
                f"Sharpe: {_num(bench_stats['sharpe'])} | "
                f"Avg Ret: {_pct(bench_stats['mu_ann'])} | Vol: {_pct(bench_stats['vol_ann'])} | "
                f"Skew: {_num(bench_stats['skew_ann'])} | ExKurt: {_num(bench_stats['ex_kurt_ann'])} | "
                f"Curr DD: {_pct(bench_stats['curr_dd'])} | "
                f"Max DD: {_pct(bench_stats['max_dd'])}"
            )
            if bench_stats["md_start"] is not None and bench_stats["md_end"] is not None:
                caption_bench += f" | Max DD Window: {bench_stats['md_start']:%Y-%m-%d} → {bench_stats['md_end']:%Y-%m-%d}"
            caption = f"{caption}\n{caption_bench}"

        # --- Write note.txt (readable doc) with both sections ---
        note_lines = []
        note_lines += [
            "Strategy statistics",
            f"  Sample: {start_str} to {end_str}",
            f"  Annualized return: {_pct(mu_ann)}",
            f"  Annualized volatility: {_pct(vol_ann)}",
            f"  Annualized Sharpe: {_num(sharpe)}",
            f"  Skew (annualized): {_num(skew_ann)}",
            f"  Excess kurtosis (annualized): {_num(ex_kurt_ann)}",
            f"  Current drawdown: {_pct(curr_dd)}",
        ]
        if (md_start is not None) and (md_end is not None):
            note_lines.append(f"  Max drawdown: {_pct(max_dd)} [{md_start:%Y-%m-%d} → {md_end:%Y-%m-%d}]")
        else:
            note_lines.append(f"  Max drawdown: {_pct(max_dd)}")

        if bench_stats is not None:
            note_lines += [
                "",
                f"Benchmark statistics — {bench_name}",
                f"  Sample: {start_str} to {end_str}",
                f"  Annualized return: {_pct(bench_stats['mu_ann'])}",
                f"  Annualized volatility: {_pct(bench_stats['vol_ann'])}",
                f"  Annualized Sharpe: {_num(bench_stats['sharpe'])}",
                f"  Skew (annualized): {_num(bench_stats['skew_ann'])}",
                f"  Excess kurtosis (annualized): {_num(bench_stats['ex_kurt_ann'])}",
                f"  Current drawdown: {_pct(bench_stats['curr_dd'])}",
            ]
            if bench_stats["md_start"] is not None and bench_stats["md_end"] is not None:
                note_lines.append(
                    f"  Max drawdown: {_pct(bench_stats['max_dd'])} "
                    f"[{bench_stats['md_start']:%Y-%m-%d} → {bench_stats['md_end']:%Y-%m-%d}]"
                )
            else:
                note_lines.append(f"  Max drawdown: {_pct(bench_stats['max_dd'])}")

        performance_statistics_txt.parent.mkdir(parents=True, exist_ok=True)
        with open(performance_statistics_txt, "w", encoding="utf-8") as f:
            f.write("\n".join(note_lines) + "\n")

        # --- Plot PnL with shaded MAX DD + markers ---
        rc = {
            "figure.figsize": (12, 6),
            "figure.dpi": 160,
            "savefig.dpi": 320,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "legend.fontsize": 10,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
        }

        def _k_formatter(x, _):
            # format large numbers nicely (e.g., 12,345 -> 12.3k; 1,234,567 -> 1.23m)
            absx = abs(x)
            if absx >= 1_000_000:
                return f"{x/1_000_000:.2f}m"
            if absx >= 1_000:
                return f"{x/1_000:.1f}k"
            return f"{x:,.0f}"

        with mpl.rc_context(rc):
            fig, ax = plt.subplots()
            ax.plot(cum_pnl.index, cum_pnl.values, lw=2.2, label="Cumulative PnL")
            # Benchmark dashed line (no shading)
            if bench_cum_pnl is not None:
                ax.plot(
                    bench_cum_pnl.index,
                    bench_cum_pnl.values,
                    lw=1.8,
                    alpha=0.95,
                    linestyle="--",          # <- dashed
                    label=f"Benchmark ({bench_name})",
                )

            if (md_start is not None) and (md_end is not None) and (md_start <= md_end):
                ax.axvspan(md_start, md_end, color="tab:red", alpha=0.12, label="Max drawdown")
                ax.scatter([md_start, md_end],
                           [cum_pnl.loc[md_start], cum_pnl.loc[md_end]],
                           s=30, zorder=5, marker="x", color="#FFD700")

            ax.set_title(f"Cumulative Portfolio PnL (Initial Capital: {initial_capital:,.0f})", pad=10)
            ax.set_xlabel("Date")
            ax.set_ylabel("Cumulative PnL")
            locator = AutoDateLocator(minticks=4, maxticks=8)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
            ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
            ax.legend(loc="upper left")
            fig.tight_layout()
            fig.subplots_adjust(bottom=0.20)  # more bottom space for extra caption lines
            fig.text(0.5, 0.028, caption, ha="center", va="bottom", fontsize=9, linespacing=1.15)
            plt.savefig(fig_path, facecolor="white")
            plt.close(fig)
        try: 
            plain_caption = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", caption)  # replace \mathbf{text} → text
            plain_caption = plain_caption.replace("\u2009", "")             # replace thin spaces
            plain_caption = plain_caption.replace("—", "-").replace("→", "->")  # ASCII-friendly symbols
            backtester.logger.info("Performance: " + plain_caption)
        except Exception: 
            pass
        return {
            "cumulative_pnl": str(fig_path),
            "performance_statistics_txt": str(performance_statistics_txt),
        }