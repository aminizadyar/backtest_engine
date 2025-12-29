# Import the libraries

import pandas as pd
from pathlib import Path
from abc import ABC, abstractmethod
from configs.helper.CfgNode import CfgNode
from utils.path_info import data_path
from utils.general_utils import lazy_property

# Define the DataLoader parent class

class DataLoader(ABC):
    """
    Abstract base class for data loaders.

    Attributes:
        cfg (CfgNode): Configuration tree describing the loader setup.
        data_source (str): Identifier of the upstream data provider.
        asset_info (str): Csv filename containing additional asset metadata.
        asset_dir (Path): Root directory where asset-level data is stored or retrieved.
        asset_list (list[str]): Assets that should be included in the data payload.
        data_format (str): Data organisation expected from the loader.
        calendar_source (str): Calendar policy required to align observations.
        calendar_source_param (str): Parameter passed to ``calendar_source`` to refine its behavior.
    """

    def __init__(self, cfg: CfgNode):
        self.cfg = cfg
        self.data_source = cfg.DATA_LOADER.DATA_SOURCE
        self.asset_info = cfg.DATA_LOADER.ASSET_INFO
        self.asset_dir = Path(data_path, cfg.DATA_LOADER.ASSET_DIR)
        self.asset_list = cfg.DATA_LOADER.ASSET_LIST
        self.data_format = cfg.DATA_LOADER.DATA_FORMAT
        self.calendar_source = cfg.DATA_LOADER.CALENDAR_SOURCE
        self.calendar_source_param = cfg.DATA_LOADER.CALENDAR_SOURCE_PARAM

    def _asset_check(self):
        """
        TODO: Add docstring
        """
        # check self.asset_dir exist, if not create,
        if self.asset_info is None:
            return
        else:
            assert isinstance(self.asset_info, str) and self.asset_info.endswith('.csv')
            # tmp_asset_info = pd.read_csv(self.asset_info)
            # TODO: Complete method

        return

    @abstractmethod
    def refresh(self):
        """
        TODO: Add docstring
        """
        raise NotImplementedError

    @abstractmethod
    def load(self, fields: list or str):
        """
        TODO: Add docstring
        """
        raise NotImplementedError

    def load_field(self, field):
        """
        TODO: Add docstring
        """
        raise NotImplementedError

    @abstractmethod
    def save(self):
        """
        TODO: Add docstring
        """
        raise NotImplementedError

    @lazy_property
    def prices(self) -> pd.DataFrame:
        """
        pd.DataFrame: Cached accessor for the primary price field.
        """
        return self._load_prices()

    @abstractmethod
    def _load_prices(self) -> pd.DataFrame:
        """
        TODO: Add docstring
        """
        raise NotImplementedError
