"""Project configuration.

Every path can be overridden with an environment variable, which keeps the
notebooks unchanged when the project is moved (for example to Colab).
"""
import os
from pathlib import Path


def _path(env_name, default):
    return Path(os.environ.get(env_name, default))


# ---------------------------------------------------------------- paths
# BASE_DIR is the project root (the folder that contains ssd/), found from
# this file's own location so it works wherever the project is copied.
BASE_DIR = Path(__file__).resolve().parent.parent

# DATA_DIR is the external drive holding the USGS data.
DATA_DIR = Path(os.environ.get("SSD_DATA_DIR", "/Volumes/SSD PROJECT"))

RAW_DIR = _path("SSD_RAW_DIR", DATA_DIR / "extracted" / "2019")
CUBE_DIR = _path("SSD_CUBE_DIR", DATA_DIR / "cache_v2")
RUN_DIR = _path("SSD_RUN_DIR", BASE_DIR / "runs")

# ---------------------------------------------------------------- data
YEAR = 2019
MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]

# Agronomic stress thresholds for 0 to 5 cm volumetric soil moisture (m3/m3)
WILT_LO = 0.10
OPT_LO = 0.15
OPT_HI = 0.35
SAT_HI = 0.45

# The STF-SSM GeoTIFFs carry no nodata tag. Ocean, the Great Lakes, Canada
# and Mexico are written as exactly 0.0, so a value must be strictly
# positive to count as an observation.
VALID_MIN = 0.0      # exclusive
VALID_MAX = 1.0      # inclusive

BLOCK = 4            # 1 km cells aggregated to 4 km for modelling
MIN_BLOCK_FRAC = 0.5  # a 4 km cell needs at least half of its 1 km cells valid

# ---------------------------------------------------------------- task
LOOKBACK = 21        # days of history given to every model
HORIZONS = (1, 3, 7)  # forecast lead times in days

# Temporal split, defined on target dates so that no training target falls
# inside the validation or test windows.
TRAIN_END = "2019-08-31"
VAL_START = "2019-09-01"
VAL_END = "2019-10-31"
TEST_START = "2019-11-01"
TEST_END = "2019-12-31"

# Spatial blocking: 256 km blocks, 20 percent held out, 52 km buffer
# (more than 50 km between training and held-out cells).
SPATIAL_BLOCK = 64   # cells of 4 km
HOLDOUT_FRAC = 0.20
BUFFER = 13          # cells of 4 km
MIN_BLOCK_LAND = 0.10

SEED = 42
