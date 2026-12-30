"""Register only the segmentation wrapper and Volt backbone."""

from .builder import build_model
from .default import DefaultSegmentorV2
from .volt import Volt
