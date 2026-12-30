"""Clean, modular, zero-legacy-flag continuous control framework (`src/clean_rl/`)."""
from src.clean_rl.config import CleanRLConfig
from src.clean_rl.trainer import train_clean_rl

__all__ = ["CleanRLConfig", "train_clean_rl"]
