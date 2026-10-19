"""GeoRasterClassify: multispectral land-surface classification end to end."""

import os

# Keep TensorFlow import logs quiet in CLI and test output.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

__version__ = "0.1.0"
