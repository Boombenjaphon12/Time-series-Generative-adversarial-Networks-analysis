import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class RecurrentNet(nn.Module):
    """GRU stack followed by a linear layer and an optional sigmoid."""

    def __init__(self, in_dim, hidden, out_dim, layers, sigmoid=True, bidirectional=False):
        super().__init__()
        self.rnn = nn.GRU(in_dim, hidden, num_layers=layers, batch_first=True,
                          bidirectional=bidirectional)
        self.fc = nn.Linear(hidden * (2 if bidirectional else 1), out_dim)
        self.sigmoid = sigmoid

    def forward(self, x):
        h, _ = self.rnn(x)
        out = self.fc(h)
        return torch.sigmoid(out) if self.sigmoid else out


class TimeGAN:
    def __init__(self, n_features, hidden=24, layers=3, lr=1e-3, gamma=1.0, device="cpu"):
        self.n_features, self.device, self.gamma = n_features, device, gamma
        self.embedder = RecurrentNet(n_features, hidden, hidden, layers).to(device)
        self.recovery = RecurrentNet(hidden, hidden, n_features, layers).to(device)
        self.generator = RecurrentNet(n_features, hidden, hidden, layers).to(device)## generator
        self.supervisor = RecurrentNet(hidden, hidden, hidden, max(layers - 1, 1)).to(device)
        self.discriminator = RecurrentNet(hidden, hidden, 1, layers, sigmoid=False,## discriminator
                                          bidirectional=True).to(device)
        er = list(self.embedder.parameters()) + list(self.recovery.parameters())
        gs = list(self.generator.parameters()) + list(self.supervisor.parameters())
        self.opt_e = torch.optim.Adam(er, lr=lr)
        self.opt_g = torch.optim.Adam(gs, lr=lr)
        self.opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=lr)
        self.history = {"phase1_recon": [], "phase2_sup": [], "phase3_g": [], "phase3_d": []}

    # ---- helpers ----
    def _batch(self, data, batch):
        idx = np.random.randint(0, len(data), size=min(batch, len(data)))
        return data[idx]

    def _noise(self, n, seq_len):
        return torch.rand(n, seq_len, self.n_features, device=self.device)

    @staticmethod
    def _sup_loss(h, h_hat_sup):
        return F.mse_loss(h_hat_sup[:, :-1, :], h[:, 1:, :])          # L_s, Eq. 12

    def fit(self, data, it_embed, it_sup, it_joint, batch=128, log_every=1000):
        """data: numpy array (N, seq_len, n_features), any scale."""
        self.seq_len = data.shape[1]
        flat = data.reshape(-1, self.n_features)
        self.d_min, self.d_max = flat.min(axis=0), flat.max(axis=0)
        x_all = torch.tensor((data - self.d_min) / (self.d_max - self.d_min + 1e-7),
                             dtype=torch.float32, device=self.device)
        bce = nn.BCEWithLogitsLoss()
        t0 = time.time()
        mins = lambda: f"[{(time.time() - t0) / 60:5.1f} min]"

        # ---- Phase 1: autoencoder ----
        for it in range(1, it_embed + 1):
            x = self._batch(x_all, batch)
            x_tilde = self.recovery(self.embedder(x))
            loss = 10 * torch.sqrt(F.mse_loss(x_tilde, x) + 1e-8) 
            self.opt_e.zero_grad(); loss.backward(); self.opt_e.step()
            self.history["phase1_recon"].append(loss.item())
            if it % log_every == 0 or it == it_embed:
                print(f"{mins()} Phase 1 embedding  {it:5d}/{it_embed}  recon loss {loss.item():.4f}")

        # ---- Phase 2: supervised ----
        for it in range(1, it_sup + 1):
            x = self._batch(x_all, batch)
            with torch.no_grad():
                h = self.embedder(x)
            loss = self._sup_loss(h, self.supervisor(h))
            self.opt_g.zero_grad(); loss.backward(); self.opt_g.step()
            self.history["phase2_sup"].append(loss.item())
            if it % log_every == 0 or it == it_sup:
                print(f"{mins()} Phase 2 supervised {it:5d}/{it_sup}  sup loss {loss.item():.5f}")

        # ---- Phase 3: joint training ----
        for it in range(1, it_joint + 1):
            for _ in range(2):                         # generator gets 2 steps per discriminator step
                x = self._batch(x_all, batch)
                z = self._noise(len(x), self.seq_len)
                h = self.embedder(x)
                h_hat_sup = self.supervisor(h)
                e_hat = self.generator(z)
                h_hat = self.supervisor(e_hat)
                x_hat = self.recovery(h_hat)
                y_fake, y_fake_e = self.discriminator(h_hat), self.discriminator(e_hat)

                g_loss_u = bce(y_fake, torch.ones_like(y_fake))                  # L_u, Eq. 13
                g_loss_u_e = bce(y_fake_e, torch.ones_like(y_fake_e))
                g_loss_s = self._sup_loss(h, h_hat_sup)
                g_loss_v1 = torch.mean(torch.abs(x_hat.std(0) - x.std(0)))       # moment matching
                g_loss_v2 = torch.mean(torch.abs(x_hat.mean(0) - x.mean(0)))
                g_loss = (g_loss_u + self.gamma * g_loss_u_e
                          + 100 * torch.sqrt(g_loss_s + 1e-8) + 100 * (g_loss_v1 + g_loss_v2))
                self.opt_g.zero_grad(); g_loss.backward(); self.opt_g.step()

                h = self.embedder(x)                                              # embedder update
                x_tilde = self.recovery(h)
                
                e_loss = (10 * torch.sqrt(F.mse_loss(x_tilde, x) + 1e-8)+ 0.1 * self._sup_loss(h, self.supervisor(h)))       
                self.opt_e.zero_grad(); e_loss.backward(); self.opt_e.step()

            x = self._batch(x_all, batch)                                         # discriminator update
            z = self._noise(len(x), self.seq_len)
            with torch.no_grad():
                h = self.embedder(x)
                e_hat = self.generator(z)
                h_hat = self.supervisor(e_hat)
            y_real = self.discriminator(h)
            y_fake = self.discriminator(h_hat)
            y_fake_e = self.discriminator(e_hat)
            d_loss = (bce(y_real, torch.ones_like(y_real)) + bce(y_fake, torch.zeros_like(y_fake))
                      + self.gamma * bce(y_fake_e, torch.zeros_like(y_fake_e)))
            if d_loss.item() > 0.15:                   # only train D when it is not already winning
                self.opt_d.zero_grad(); d_loss.backward(); self.opt_d.step()

            self.history["phase3_g"].append(g_loss.item())
            self.history["phase3_d"].append(d_loss.item())
            if it % log_every == 0 or it == it_joint:
                print(f"{mins()} Phase 3 joint      {it:5d}/{it_joint}  G {g_loss.item():.4f} | "
                      f"D {d_loss.item():.4f} | sup {g_loss_s.item():.5f}")
        print(f"TimeGAN training time: {(time.time() - t0) / 60:.1f} min")
        return self

    @torch.no_grad()
    def generate(self, n):
        for m in (self.generator, self.supervisor, self.recovery):
            m.eval()
        out = []
        for start in range(0, n, 1024):
            z = self._noise(min(1024, n - start), self.seq_len)
            out.append(self.recovery(self.supervisor(self.generator(z))).cpu().numpy())
        x_hat = np.concatenate(out)
        return x_hat * (self.d_max - self.d_min + 1e-7) + self.d_min