"""V2 data: folds, calendar, train-fold normaliser, 28-day windows (see v2/DECISIONS.md)."""
from .calendar import VALUES, WELLNESS, load, prepare  # noqa: F401
from .folds import QUARTERS, Fold, fold  # noqa: F401
from .normalize import FoldScaler, rolling_mean_7d  # noqa: F401
from .windows import FoldData, WindowSet, build, eligible_targets, load_fold  # noqa: F401
