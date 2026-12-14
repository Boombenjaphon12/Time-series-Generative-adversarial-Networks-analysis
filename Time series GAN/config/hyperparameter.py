# ---------------- Data ----------------
# src/utils.py
import random
import numpy as np
import torch




def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


TICKER      = "^FTSE"        # S&P 500 index (any Yahoo Finance ticker works)
START_DATE  = "2015-01-01"   # first day to download
END_DATE    = None           # None = up to the latest available trading day
TRAIN_RATIO = 0.70           # paper: 70% train / 10% validation / 20% test
VAL_RATIO   = 0.10
DROP_INCOMPLETE_TODAY = True # drop today's bar if the US market has not closed yet

# ---------------- Prediction model ----------------
TARGET_MODE  = "returns"     # "returns" (recommended) or "levels" (as in the paper)
WINDOW       = 20            # T, sliding window length (paper Sec. IV-H)
N_SUBSERIES  = 4             # L, number of SSA subseries (paper Sec. IV-D)
HIDDEN       = 32            # LSTM hidden units = feature length w
DROPOUT      = 0.2
LR           = 3e-3          # paper uses 0.01; 1e-3 trains more stably
WEIGHT_DECAY = 1e-5          # L2 regularization
BATCH_SIZE   = 64
EPOCHS       = 100
PATIENCE     = 30            # early stopping on validation loss (None = off)

# ---------------- TimeGAN (Stage A) ----------------
USE_TIMEGAN       = True
SYNTH_YEARS       = 3        # train on the last 3 years of the training set, generate 3 years
TG_HIDDEN         = 24
TG_LAYERS         = 3
TG_BATCH          = 128
TG_LR             = 1e-3
TG_ITER_EMBED     = 5000     # phase 1: autoencoder (embedder + recovery)
TG_ITER_SUPERVISE = 5000     # phase 2: supervisor
TG_ITER_JOINT     = 5000     # phase 3: joint adversarial training
COMPARE_WITHOUT_SYNTHETIC = True   # also train on real data only (paper's NO_SYN)

# ---------------- Trading metrics ----------------
STRATEGY       = "long_flat" # "long_flat": hold when predicted up, cash otherwise
                             # "long_short": long when predicted up, short otherwise
RISK_FREE_RATE = 0.0         # annual risk-free rate for the Sharpe ratio

SEED      = 42
DEMO_MODE = False            # True = simulated prices (offline testing only)

assert TARGET_MODE in ("returns", "levels")
assert STRATEGY in ("long_flat", "long_short")
set_seed(SEED)