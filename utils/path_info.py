# Import the libraries

from os.path import dirname, abspath
from pathlib import Path

# Resolve project-relative directories anchored at the repo root

root_path = dirname(dirname(abspath(__file__)))
modules_path = Path(root_path, "modules")
utils_path = Path(root_path, "utils")
data_path = Path(root_path, "data")
docs_path = Path(root_path, "docs")

# Make directories

data_path.mkdir(parents=True, exist_ok=True)