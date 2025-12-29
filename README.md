# Backtest Engine

A **modular, configuration-driven Python backtesting framework** for systematic trading strategies.  
Designed for **research, and prototyping**, with a strong emphasis on **reproducibility, clarity, and extensibility**.

This repository currently includes:
- A general-purpose **BackTester engine**
- A **CSV-based data loader**
- Automated **portfolio performance reporting**
- Automated experiment tracking
- A clean **YAML-based configuration system**

---

## Key Features

- 📐 **Abstract, extensible engine design**
  - Strategies inherit from a common `BackTester` base class
- 📊 **Flexible PnL engine**
  - Supports units-based trading, execution lags, transaction costs, and benchmarks
- 🧩 **Pluggable data loaders**
  - Current implementation supports local CSV data
- ⚙️ **Configuration-driven experiments**
  - All parameters controlled via YAML configs
- 📁 **Automatic experiment bookkeeping**
  - Timestamped results, logs, reports, and serialized strategy states
- 📈 **Built-in performance reporting**
  - Cumulative PnL plots, Sharpe, drawdowns, skewness, kurtosis

---


