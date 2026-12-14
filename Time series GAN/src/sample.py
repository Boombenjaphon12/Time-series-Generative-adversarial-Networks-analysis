#### preprocessing: load data, encode to model space, split into train/val/test
import numpy as np
from src.data import  CLOSE , FEATURES
from config.hyperparameter import TARGET_MODE,WINDOW
from src.data import  df ,  n_train , n_rows , n_val

# ["Open", "High", "Low", "Close", "Volume"]
raw_values = df[FEATURES].to_numpy(dtype=float) # (N, 5) raw OHLCV values, used only in "levels" mode
lv_min = raw_values[:n_train].min(axis=0)     # used only in "levels" mode, fitted on train days
lv_max = raw_values[:n_train].max(axis=0)


def encode(block):
    """Raw OHLCV block (N, len, 5) -> model space. Only the first WINDOW days are used as reference."""
    if TARGET_MODE == "returns":
        ref_close = block[:, WINDOW - 1, CLOSE][:, None, None]
        out = np.empty_like(block)
        out[..., :4] = block[..., :4] / ref_close - 1.0
        ref_vol = block[:, :WINDOW, 4].mean(axis=1, keepdims=True)
        out[..., 4] = np.log(block[..., 4] / ref_vol)
        return out
    return (block - lv_min) / (lv_max - lv_min)


def decode_close(y_model, ref_close):
    """Model-space close -> price."""
    if TARGET_MODE == "returns":
        return ref_close * (1.0 + y_model)
    return y_model * (lv_max[CLOSE] - lv_min[CLOSE]) + lv_min[CLOSE]


starts = np.arange(n_rows - WINDOW)
target_idx = starts + WINDOW
blocks = np.stack([raw_values[s:s + WINDOW + 1] for s in starts])   # (N, 21, 5)
seqs = encode(blocks)                                                # model space
ref_close_all = blocks[:, WINDOW - 1, CLOSE]                         # last input close
actual_close_all = blocks[:, WINDOW, CLOSE]                          # target close (price)

is_train = target_idx < n_train
is_val = (target_idx >= n_train) & (target_idx < n_train + n_val)
is_test = target_idx >= n_train + n_val ## n_test = n_rows - n_train - n_val

seqs_train, seqs_val, seqs_test = seqs[is_train], seqs[is_val], seqs[is_test]
test_dates = df.index[target_idx[is_test]]
print("Windows  train:", len(seqs_train), "| validation:", len(seqs_val), "| test:", len(seqs_test))
print("Window shape:", seqs.shape[1:], "(days, features)")