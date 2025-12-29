# Import the libraries
import argparse
from pathlib import Path
from datetime import datetime

# Define general utils

def parse_args():
    """
    Parse command-line flags for the trading engine entrypoint.

    Returns:
        argparse.Namespace: Populated namespace containing parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description='Backtester')
    parser.add_argument(
        '-c',
        '--config-file',
        help="experiment configs file",
        type=str,
    )
    args = parser.parse_args()
    return args


class lazy_property:
    """
    Descriptor that computes a value once and caches it on the instance.
    """
    def __init__(self, func):
        self.func = func
        self.__name__ = func.__name__

    def __get__(self, instance, owner):
        if instance is None:
            return self
        value = self.func(instance)
        setattr(instance, self.__name__, value)
        return value
    