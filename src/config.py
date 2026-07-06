"""
config.py
---------
Central configuration for file paths and shared constants used across the
pipeline. Keeping these in one place avoids hard-coded paths scattered
throughout the codebase and makes the project portable.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"

for _dir in (PROCESSED_DATA_DIR, FIGURES_DIR, TABLES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Raw input files
# ---------------------------------------------------------------------------
FEAR_GREED_FILE = RAW_DATA_DIR / "fear_greed_index.csv"
HISTORICAL_TRADES_FILE = RAW_DATA_DIR / "historical_data.csv"

# ---------------------------------------------------------------------------
# Processed outputs
# ---------------------------------------------------------------------------
MERGED_TRADES_FILE = PROCESSED_DATA_DIR / "merged_trades.csv"
TRADES_WITH_FEATURES_FILE = PROCESSED_DATA_DIR / "trades_with_features.csv"
DAILY_SUMMARY_FILE = PROCESSED_DATA_DIR / "daily_account_summary.csv"
SENTIMENT_SUMMARY_FILE = TABLES_DIR / "sentiment_performance_summary.csv"

# ---------------------------------------------------------------------------
# Analytical constants
# ---------------------------------------------------------------------------
# Directions that represent a position being CLOSED (i.e. rows where
# "Closed PnL" is a realized, decision-relevant outcome rather than 0 by
# construction). Opening trades almost always carry Closed PnL == 0.
CLOSING_DIRECTIONS = {
    "Close Long",
    "Close Short",
    "Sell",
    "Buy",
    "Short > Long",
    "Long > Short",
    "Liquidated Isolated Short",
    "Auto-Deleveraging",
    "Settlement",
}

# Fixed, ordered category list so plots/tables always display sentiment
# from most fearful to most greedy instead of alphabetically.
SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

RANDOM_SEED = 42
