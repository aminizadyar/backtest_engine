import pandas as pd
from utils.general_utils import lazy_property
from modules.dataloader.DataLoader import DataLoader
from configs.helper.CfgNode import CfgNode
from pathlib import Path


class EquityDataLoaderCSV(DataLoader):

    """
    CSV-backed implementation of :class:`DataLoader` for local equity data.

    This loader reads pre-exported CSV files from disk into a unified
    (time × assets) panel, returning prices and other requested fields.
    It supports both ``panel_data`` (one CSV per field) and
    ``time_series_data`` (one CSV per asset/field) layouts.

    Attributes
    ----------
    cfg : CfgNode
        Experiment configuration tree describing where and how to locate data.
    asset_dir : pathlib.Path
        Directory containing CSV files (from ``cfg.DATA_LOADER.ASSET_DIR``).
    asset_list : list[str]
        Assets included in the universe; determines which columns are loaded.
    data_format : str
        Either ``"panel_data"`` or ``"time_series_data"`` determining file layout.

    Notes
    -----
    This loader is typically used for offline backtests. The CSV directory must already contain
    field files such as ``adjusted_price.csv`` or per-asset folders.
    """

    def __init__(self, cfg: CfgNode):
        super().__init__(cfg)


    def refresh(self) -> None:
        raise NotImplementedError("refresh() not implemented yet.")

    def load(self, fields):
        # check field in fields, if this class has this method, if not, raise error,
        # if yes, if it is wrapped with lazy_property, we return if, if not, we use a new method, load_field() method, we implement if later, just give me a signature.
        results: dict[str, pd.DataFrame] = {"prices": self.prices}

        for field in fields:
            attr = getattr(self.__class__, field, None)  # get the class attribute, not bound value
            if isinstance(attr, lazy_property):
                # Accessing will trigger lazy load if not already cached
                results[field] = getattr(self, field)
            else:
                # Fall back to generic loader
                results[field] = self.load_field(field)
        return results


    def save(self) -> pd.DataFrame:
        raise NotImplementedError("save() not implemented yet.")

    def _load_prices(self) -> pd.DataFrame:
        return self.adjusted_price

    @lazy_property
    def adjusted_price(self) -> pd.DataFrame:
        adjusted_price = self.load_field('adjusted_price')
        return adjusted_price

    def load_field(self, field: str) -> pd.DataFrame:
        if self.data_format == "panel_data":
            field_data = pd.read_csv(Path(self.asset_dir, f"{field}.csv"), index_col=0, parse_dates=True)
        elif self.data_format == "time_series_data":
            # todo, check if asset_lists have data.
            field_data = pd.DataFrame()

            for asset in self.asset_list:
                asset_data = pd.read_csv(
                    Path(self.asset_dir, field, f"{asset}.csv"), index_col=0, parse_dates=True
                )
                asset_data.columns = [asset]
                field_data = pd.concat([field_data, asset_data], axis=1)
            # todo sort index, drop, merge with calendar?
        else:
            raise ValueError

        return field_data


if __name__ == "__main__":  # For test
    from main import setup
    from utils.general_utils import parse_args
    import sys
    if len(sys.argv) == 1:
        sys.argv.extend(["-c", "../../configs/test.yaml"])  # volatility_scaling, trend_following, base

    args = parse_args()
    cfg = setup(args)
    simple_equity_loader = EquityDataLoaderCSV(cfg)
    prices = simple_equity_loader.prices
    print(prices)
