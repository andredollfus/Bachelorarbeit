"""Machine learning models package."""
from .power_models import ClearSkyModel, SnowCoverModel
from .snow_detection import SnowDetector, load_manual_snow_days, apply_manual_labels
from .fuzzy_system import FuzzySnowInference

__all__ = [
    'ClearSkyModel',
    'SnowCoverModel',
    'SnowDetector',
    'load_manual_snow_days',
    'apply_manual_labels',
    'FuzzySnowInference'
]
