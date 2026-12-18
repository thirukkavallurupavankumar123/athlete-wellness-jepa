"""Configuration for Synth V0.

Every knob that encodes a *decision* from the handoff (or a decision we had to
make because the handoff was ambiguous) lives here, so it can be logged with
each run and changed without touching code.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple

# The seven SoccerMon wellness items, in a fixed order used everywhere.
WELLNESS_VARS: Tuple[str, ...] = (
    "readiness",
    "fatigue",
    "sleep_duration",
    "sleep_quality",
    "stress",
    "soreness",
    "mood",
)

# Plausible ranges used only for data-quality checks (values outside -> NaN and
# counted in the data-quality report). ASSUMPTION: SoccerMon scales are
# readiness 0-10, sleep duration in hours, the rest 1-5. Adjust if the audit
# found otherwise.
WELLNESS_RANGES = {
    "readiness": (0.0, 10.0),
    "fatigue": (1.0, 5.0),
    "sleep_duration": (0.0, 24.0),
    "sleep_quality": (1.0, 5.0),
    "stress": (1.0, 5.0),
    "soreness": (1.0, 5.0),
    "mood": (1.0, 5.0),
}
RPE_RANGE = (0.0, 10.0)
DURATION_RANGE_MIN = (0.0, 600.0)

N_TRAIN_FEATURES = 5   # session_count, total_duration, dw_mean_rpe, training_available, days_since_last_training
N_WELL_FEATURES = 15   # 7 values + 7 masks + days_since_prev_wellness


@dataclass
class DataConfig:
    history_days: int = 7

    # Forward-time split, assigned by TARGET date (t+1).
    train_end: str = "2021-06-30"
    val_start: str = "2021-07-01"
    val_end: str = "2021-09-30"
    test_start: str = "2021-10-01"
    test_end: str = "2021-12-31"
    # Targets in the first `purge_days` of val/test are dropped. With
    # purge_days == history_days no val/test *input* day is a train *target* day.
    purge_days: int = 7

    days_since_cap: int = 28

    # How to treat a calendar day with no logged session (handoff ambiguity).
    # The training token is PRESENT (a real rest day: zero exposure,
    # training_available=0) if the last logged session is <= rest_day_max_gap
    # days ago; otherwise the day is treated as "training genuinely
    # unavailable" and the token is MASKED.
    #   rest_day_max_gap = 0  -> literal reading: mask every no-session day.
    rest_day_max_gap: int = 7

    require_complete_target: bool = True
    # 'train_and_wellness' = >=1 real session day AND >=1 wellness day in history
    # 'any_wellness' | 'all'
    cohort: str = "train_and_wellness"

    # days_since_prev_wellness fed to the EMA target encoder is fixed to this
    # canonical value so the target representation encodes wellness only,
    # not the (context-predictable) reporting gap.
    target_days_since_prev: float = 1.0


@dataclass
class ModelConfig:
    d_model: int = 64
    enc_hidden: int = 32
    n_heads: int = 4
    ffn_hidden: int = 128
    pred_hidden: int = 128
    dropout: float = 0.1
    fusion: str = "cross_attention"   # or "concat" (ablation)


@dataclass
class TrainConfig:
    epochs: int = 150
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ema_momentum: float = 0.99
    ema_momentum_final: Optional[float] = None   # e.g. 0.999 -> cosine schedule
    var_reg_weight: float = 0.0     # enable only if collapse is observed
    var_reg_gamma: float = 1.0      # target per-dim std = gamma / sqrt(d) on L2-normalised embeddings
    eval_every: int = 5
    patience: int = 6               # in eval rounds
    probe_alphas: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    seed: int = 0
    device: str = "cpu"


@dataclass
class RunConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self):
        return asdict(self)
