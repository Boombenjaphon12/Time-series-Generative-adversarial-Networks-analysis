import os
import numpy as np
import torch
from src.data import FEATURES, CLOSE, MV_IDX
from src.sample import seqs_train
from config.hyperparameter import WINDOW, N_SUBSERIES


def ssa_decompose_batch(series, n_components):
    """series: (B, N) -> (B, n_components, N). Vectorised per-window causal SSA."""
    B, N = series.shape
    lw = N // 2                          # embedding window length
    k = N - lw + 1
    traj = np.lib.stride_tricks.sliding_window_view(series, lw, axis=1).transpose(0, 2, 1)  # (B, lw, k)
    U, S, Vt = np.linalg.svd(traj, full_matrices=False)

    # Diagonal-averaging matrix: element (i, j) belongs to time step i + j
    anti = np.add.outer(np.arange(lw), np.arange(k)).ravel()
    avg = np.zeros((N, lw * k))
    avg[anti, np.arange(lw * k)] = 1.0
    avg /= avg.sum(axis=1, keepdims=True)

    comps = np.empty((B, n_components, N))
    for m in range(n_components):
        rank1 = S[:, m, None, None] * U[:, :, m, None] * Vt[:, m, None, :]   # (B, lw, k)
        comps[:, m, :] = rank1.reshape(B, -1) @ avg.T
    return comps


# Standardisation statistics: computed strictly from real training windows
x_mean = seqs_train[:, :WINDOW, :].reshape(-1, len(FEATURES)).mean(axis=0)
x_std = seqs_train[:, :WINDOW, :].reshape(-1, len(FEATURES)).std(axis=0)
x_std = np.where(x_std < 1e-8, 1.0, x_std)
y_mean = seqs_train[:, WINDOW, CLOSE].mean()
y_std = seqs_train[:, WINDOW, CLOSE].std()


def inputs_to_tensors(x_model):
    """x_model: (B, WINDOW, 5) in model space -> (subseries, multi-view) tensors."""
    x = (x_model - x_mean) / x_std
    sub = ssa_decompose_batch(x[:, :, CLOSE], N_SUBSERIES)            # (B, L, T)
    mv = x[:, :, MV_IDX].transpose(0, 2, 1)                           # (B, 4, T)
    return (torch.tensor(sub, dtype=torch.float32).unsqueeze(-1),
            torch.tensor(mv, dtype=torch.float32).unsqueeze(-1))


def seqs_to_tensors(s):
    sub, mv = inputs_to_tensors(s[:, :WINDOW, :])
    y = torch.tensor((s[:, WINDOW, CLOSE] - y_mean) / y_std, dtype=torch.float32).unsqueeze(-1)
    return sub, mv, y


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from src.sample import seqs_val, seqs_test

    synth_path = "outputs/synthetic_seqs.npy"
    synthetic_seqs = np.load(synth_path) if os.path.exists(synth_path) else np.empty((0, WINDOW + 1, len(FEATURES)))

    train_real = seqs_to_tensors(seqs_train)
    val_t = seqs_to_tensors(seqs_val)
    test_t = seqs_to_tensors(seqs_test)
    synth_t = seqs_to_tensors(synthetic_seqs) if len(synthetic_seqs) else None
    print("Subseries tensor:", tuple(train_real[0].shape), "| multi-view tensor:", tuple(train_real[1].shape))

    example = (seqs_test[-1:, :WINDOW, CLOSE] - x_mean[CLOSE]) / x_std[CLOSE]
    parts = ssa_decompose_batch(example, N_SUBSERIES)[0]
    fig, axes = plt.subplots(N_SUBSERIES + 1, 1, figsize=(10, 1.6 * (N_SUBSERIES + 1)), sharex=True)
    axes[0].plot(example[0], color="red"); axes[0].set_ylabel("close")
    for m in range(N_SUBSERIES):
        axes[m + 1].plot(parts[m], color="blue"); axes[m + 1].set_ylabel(f"sub {m + 1}")
    axes[0].set_title("SSA decomposition of one 20-day close window (standardised)")
    plt.tight_layout()
    plt.show()