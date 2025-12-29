from configs.helper.CfgNode import CfgNode

_C = CfgNode()
# Consumers can get configs by:
cfg = _C

# ------------------------------------------ step : dataloader -------------------------------------------------------
_C.DATA_LOADER = CfgNode()
_C.DATA_LOADER.ADDITIONAL_CONFIG = None
_C.DATA_LOADER.NAME = "simple_dataloader"  # Fixme: Class or Instance?
_C.DATA_LOADER.DATA_SOURCE = "local_csv" 
_C.DATA_LOADER.ASSET_INFO = ""  # None or "$filename.csv" (asset info from external csv file
_C.DATA_LOADER.ASSET_DIR = "./data/assets"
_C.DATA_LOADER.ASSET_LIST = []
_C.DATA_LOADER.DATA_FORMAT = "panel_data"  # "panel_data" or "time_series_data"
_C.DATA_LOADER.CALENDAR_SOURCE = ""  # "" (union or intersection from data), "exchange", "external_files"
_C.DATA_LOADER.CALENDAR_SOURCE_PARAM = "Union"  # "Union", "Intersection", "US", "UK", ..., "$filename.csv"

# ------------------------------------------ step  : strategy ---------------------------------------------------------
_C.STRAT = CfgNode()
_C.STRAT.INITIAL_CAPITAL = 1000         # Initial capital for backtesting (in currency units)
_C.STRAT.ADDITIONAL_CONFIG = None


# ------------------------------------------ step  : output ---------------------------------------------------------
_C.OUTPUT = CfgNode()
_C.OUTPUT.ROOT = "./results"


