"""Fixed values that are part of the code's meaning. User-tunable values belong in configs/default.yaml."""

DATA_ROOT_ENV = "SPATIAL_DATA_ROOT"
DEFAULT_DATA_ROOT_NAME = "spatial-data"  # under the home directory when SPATIAL_DATA_ROOT is unset
DATA_SUBDIRS = ("annotations", "images", "weights", "work")
DEFAULT_DETECTOR = "torchvision_maskrcnn_v2"
LABEL_NOTE = "rule-based labels, not ground truth"
