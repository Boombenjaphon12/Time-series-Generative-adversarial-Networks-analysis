
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config.hyperparameter import (
    SEED, BATCH_SIZE, LR, WEIGHT_DECAY, EPOCHS, PATIENCE, HIDDEN, DROPOUT, N_SUBSERIES
)
from src.sample import decode_close
from src.ssa import y_mean, y_std
from src.utils import set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ProposedFinancialModel(nn.Module):
    def __init__(self, L=4, w=32, n_views=4, dropout=0.2):
        super().__init__()
        # Stage B: subseries feature interaction
        self.sub_lstms = nn.ModuleList([nn.LSTM(1, w, batch_first=True) for _ in range(L)])
        self.sub_attention = nn.MultiheadAttention(embed_dim=w, num_heads=1, batch_first=True)
        self.linear_fusion = nn.Linear(L * w, w)
        # Stage C: multi-view series feature interaction
        self.mv_lstms = nn.ModuleList([nn.LSTM(1, w, batch_first=True) for _ in range(n_views)])
        self.mv_attention = nn.MultiheadAttention(embed_dim=w, num_heads=1, batch_first=True)
        # Stage D: prediction
        self.dropout = nn.Dropout(dropout)
        self.final_linear = nn.Linear(2 * w, 1)

    def forward(self, subseries, multiview):
        B = subseries.size(0)
        # Stage B
        f_sub = torch.stack([lstm(subseries[:, i])[0][:, -1] for i, lstm in enumerate(self.sub_lstms)], dim=1)
        f_sub_star, _ = self.sub_attention(f_sub, f_sub, f_sub)
        f_close = self.linear_fusion(self.dropout(f_sub_star.reshape(B, -1)))
        # Stage C
        f_mv = [lstm(multiview[:, i])[0][:, -1] for i, lstm in enumerate(self.mv_lstms)]
        f_cohlv = torch.stack([f_close] + f_mv, dim=1)
        f_cohlv_star, _ = self.mv_attention(f_cohlv, f_cohlv, f_cohlv)
        f_close_star = f_cohlv_star[:, 0]
        # Stage D
        return self.final_linear(self.dropout(torch.cat([f_close, f_close_star], dim=1)))


def make_loader(tensors, shuffle):
    return DataLoader(TensorDataset(*tensors), batch_size=BATCH_SIZE, shuffle=shuffle)


def train_model(train_tensors, val_tensors, tag):
    set_seed(SEED)
    model = ProposedFinancialModel(L=N_SUBSERIES, w=HIDDEN, dropout=DROPOUT).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    train_loader = make_loader(train_tensors, True)
    val_loader = make_loader(val_tensors, False)

    history = {"train": [], "val": []}
    best_val, best_state, wait = float("inf"), None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for sub, mv, y in train_loader:
            sub, mv, y = sub.to(device), mv.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(sub, mv), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(y)
        history["train"].append(total / len(train_loader.dataset))

        model.eval()
        total = 0.0
        with torch.no_grad():
            for sub, mv, y in val_loader:
                sub, mv, y = sub.to(device), mv.to(device), y.to(device)
                total += loss_fn(model(sub, mv), y).item() * len(y)
        history["val"].append(total / len(val_loader.dataset))

        if history["val"][-1] < best_val:
            best_val, best_state, wait = history["val"][-1], copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"[{tag}] epoch {epoch:3d} | train {history['train'][-1]:.5f} | val {history['val'][-1]:.5f}")
        if PATIENCE is not None and wait >= PATIENCE:
            print(f"[{tag}] early stop at epoch {epoch} (best val {best_val:.5f})")
            break

    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_std(model, sub, mv):
    model.eval()
    out = [model(sub[i:i + 2048].to(device), mv[i:i + 2048].to(device)).cpu().numpy()
           for i in range(0, len(sub), 2048)]
    return np.concatenate(out).reshape(-1)


def to_price(pred_std, ref_close):
    return decode_close(pred_std * y_std + y_mean, ref_close)