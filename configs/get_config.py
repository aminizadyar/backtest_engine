# Import the libraries

from configs.helper.CfgNode import CfgNode

# Define the get_config funtions

def get_cfg() -> CfgNode:
    """
    Get a copy of the default configs.

    Returns:
        CfgNode: Copy of the default configuration tree.
    """
    from configs.default_config import _C

    return _C.clone()