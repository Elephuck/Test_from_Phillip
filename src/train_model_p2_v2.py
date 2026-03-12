import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import numpy as np
import pandas as pd
from data_process_p1_v2 import data_process
import os
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────
# 1. Sequence creation
# ─────────────────────────────────────────────
def create_sequences(df, feature_cols, target_col, window_size=36, step=1):
    features   = df[feature_cols].values.astype(np.float32)
    targets    = df[target_col].values.astype(np.float32)
    is_degrade = df['is_degrading'].values  # keep for stratified split

    X, y, deg_flag = [], [], []
    for i in range(0, len(features) - window_size, step):
        X.append(features[i : i + window_size])
        y.append(targets[i + window_size])
        deg_flag.append(is_degrade[i + window_size])

    return np.array(X), np.array(y), np.array(deg_flag)


# ─────────────────────────────────────────────
# 2. Stratified time-series split
#    Ensures train / val / test each contain
#    degradation samples → fixes the root cause
#    of the previous R²=-0.2 result.
# ─────────────────────────────────────────────
def time_series_split_stratified(X, y, deg_flag,
                                  val_ratio=0.15, test_ratio=0.15):
    normal_idx  = np.where(deg_flag == 0)[0]
    degrade_idx = np.where(deg_flag == 1)[0]

    def split_indices(idx, val_r, test_r):
        n        = len(idx)
        n_test   = max(1, int(n * test_r))
        n_val    = max(1, int(n * val_r))
        train    = idx[: n - n_val - n_test]
        val      = idx[n - n_val - n_test : n - n_test]
        test     = idx[n - n_test :]
        return train, val, test

    tr_n, va_n, te_n = split_indices(normal_idx,  val_ratio, test_ratio)
    tr_d, va_d, te_d = split_indices(degrade_idx, val_ratio, test_ratio)

    train_idx = np.sort(np.concatenate([tr_n, tr_d]))
    val_idx   = np.sort(np.concatenate([va_n, va_d]))
    test_idx  = np.sort(np.concatenate([te_n, te_d]))

    print(f"Train: {len(train_idx):5d}  (degradation: {deg_flag[train_idx].mean():.1%})")
    print(f"Val  : {len(val_idx):5d}  (degradation: {deg_flag[val_idx].mean():.1%})")
    print(f"Test : {len(test_idx):5d}  (degradation: {deg_flag[test_idx].mean():.1%})")

    return (X[train_idx], y[train_idx],
            X[val_idx],   y[val_idx],
            X[test_idx],  y[test_idx],
            deg_flag[train_idx])


# ─────────────────────────────────────────────
# 3. Oversample degradation sequences in train
#    Repeat degradation windows 5× so the loss
#    is not dominated by the healthy majority.
# ─────────────────────────────────────────────
def oversample_degradation(X_train, y_train, deg_train, oversample_factor=5):
    deg_idx    = np.where(deg_train == 1)[0]
    normal_idx = np.where(deg_train == 0)[0]

    X_deg = np.repeat(X_train[deg_idx], oversample_factor, axis=0)
    y_deg = np.repeat(y_train[deg_idx], oversample_factor, axis=0)

    X_bal = np.concatenate([X_train[normal_idx], X_deg], axis=0)
    y_bal = np.concatenate([y_train[normal_idx], y_deg], axis=0)

    # Shuffle the balanced set (safe: oversampled, no longer pure time-order)
    idx   = np.random.permutation(len(X_bal))
    print(f"Balanced train size: {len(X_bal)}  "
          f"(deg ratio: {(y_bal < 0.85).mean():.1%})")
    return X_bal[idx], y_bal[idx]


# ─────────────────────────────────────────────
# 4. Model: 1D-CNN + GRU
#    CNN  → captures local vibration spikes
#    GRU  → captures long-term degradation trend
# ─────────────────────────────────────────────
class CNNGRUHealth(nn.Module):
    def __init__(self, input_size, hidden_size=128, dropout=0.3):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )

        self.gru = nn.GRU(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()   # output in [0, 1]
        )

    def forward(self, x):
        # x: (B, T, F)
        x = x.permute(0, 2, 1)       # → (B, F, T)
        x = self.cnn(x)               # → (B, 64, T)
        x = x.permute(0, 2, 1)       # → (B, T, 64)
        out, _ = self.gru(x)          # → (B, T, H)
        last   = out[:, -1, :]        # last timestep → (B, H)
        return self.head(last).squeeze(-1)


# ─────────────────────────────────────────────
# 5. Segmented loss
#    Heavy penalty on CRITICAL / WARNING zones
#    so model learns degradation, not just normal
# ─────────────────────────────────────────────
class SegmentedLoss(nn.Module):
    def forward(self, pred, target):
        weight = torch.ones_like(target)
        weight[target > 0.85]                          = 1.0   # OPTIMAL
        weight[(target > 0.30) & (target <= 0.85)]    = 4.0   # CAUTION / WARNING
        weight[target <= 0.30]                         = 8.0   # CRITICAL
        return (weight * (pred - target).pow(2)).mean()


# ─────────────────────────────────────────────
# 6. Training loop
# ─────────────────────────────────────────────
def train_model(save_path, model, X_train, y_train, X_val, y_val,
                epochs=200, lr=3e-4):

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = SegmentedLoss()

    train_ds = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    # shuffle=True is safe because we already oversampled & shuffled train set
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)

    val_X_t = torch.tensor(X_val, dtype=torch.float32)
    val_y_t = torch.tensor(y_val, dtype=torch.float32)

    os.makedirs(os.path.join(save_path, 'models'), exist_ok=True)
    model_path   = os.path.join(save_path, 'models', 'best_cnn_gru_model.pt')

    best_val_loss    = float('inf')
    patience_counter = 0
    PATIENCE         = 30

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(val_X_t)
            val_loss = criterion(val_pred, val_y_t)

        if epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | "
                  f"train={np.mean(train_losses):.4f} | "
                  f"val={val_loss:.4f} | "
                  f"lr={scheduler.get_last_lr()[0]:.6f}")

        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"Best val loss: {best_val_loss:.4f}")
    model.load_state_dict(torch.load(model_path))
    return model


# ─────────────────────────────────────────────
# 7. Evaluation + health-state mapping
# ─────────────────────────────────────────────
def evaluate_and_map(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32)).numpy()

    mae = mean_absolute_error(y_test, preds)
    r2  = r2_score(y_test, preds)
    print(f"\n=== Test Results ===")
    print(f"MAE : {mae:.4f}")
    print(f"R²  : {r2:.4f}")

    def score_to_state(score):
        if   score >= 0.85: return 'OPTIMAL'
        elif score >= 0.60: return 'CAUTION'
        elif score >= 0.30: return 'WARNING'
        else:               return 'CRITICAL'

    states = [score_to_state(s) for s in preds]

    # State distribution
    from collections import Counter
    state_counts = Counter(states)
    print(f"\nPredicted state distribution: {dict(state_counts)}")

    # Plot predictions vs ground truth
    plt.figure(figsize=(12, 4))
    plt.plot(y_test,  label='Ground Truth', linewidth=1.5)
    plt.plot(preds,   label='Predicted',    linewidth=1.5, alpha=0.8)
    plt.axhline(0.85, color='green',  linestyle='--', alpha=0.5, label='OPTIMAL threshold')
    plt.axhline(0.60, color='orange', linestyle='--', alpha=0.5, label='CAUTION threshold')
    plt.axhline(0.30, color='red',    linestyle='--', alpha=0.5, label='WARNING threshold')
    plt.legend()
    plt.title('Health Score: Prediction vs Ground Truth (Test Set)')
    plt.xlabel('Time step')
    plt.ylabel('Health Score')
    plt.tight_layout()
    plt.savefig('prediction_vs_truth.png', dpi=120)
    plt.show()
    print("Plot saved to prediction_vs_truth.png")

    return preds, states


# ─────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────
def main():
    current_file = os.path.abspath(__file__)
    current_dir  = os.path.dirname(current_file)
    parent_dir   = os.path.dirname(current_dir)

    feature_cols = [
        'vibration_rms_mean', 'vibration_rms_max', 'vibration_rms_std',
        'temperature_c_mean', 'temperature_c_max',
        'power_draw_w_mean',  'operational_rpm_mean', 'operational_rpm_std',
        'vibration_rms_mean_trend_1h', 'vibration_rms_mean_trend_6h',
        'vibration_delta',    'power_per_rpm',
        'energy_tariff_high', 'backlog_high',
    ]

    # ── Data ──────────────────────────────────
    df_labeled = data_process()

    # ── Sequences ─────────────────────────────
    X, y, deg_flag = create_sequences(
        df_labeled, feature_cols, 'health_score', window_size=36
    )
    print(f"X shape: {X.shape}, y shape: {y.shape}")

    # ── Stratified split ──────────────────────
    (X_train, y_train,
     X_val,   y_val,
     X_test,  y_test,
     deg_train) = time_series_split_stratified(X, y, deg_flag)

    # ── Oversample degradation in train ───────
    X_train_bal, y_train_bal = oversample_degradation(
        X_train, y_train, deg_train, oversample_factor=5
    )

    # ── Scaling (fit on train only) ───────────
    n, t, f = X_train_bal.shape
    scaler  = StandardScaler()

    X_train_s = scaler.fit_transform(
        X_train_bal.reshape(-1, f)).reshape(n, t, f)
    X_val_s   = scaler.transform(
        X_val.reshape(-1, f)).reshape(X_val.shape[0], t, f)
    X_test_s  = scaler.transform(
        X_test.reshape(-1, f)).reshape(X_test.shape[0], t, f)

    # Save scaler for inference
    os.makedirs(os.path.join(parent_dir, 'models'), exist_ok=True)
    joblib.dump(scaler, os.path.join(parent_dir, 'models', 'feature_scaler.pkl'))
    print("Scaler saved.")

    # ── Model ─────────────────────────────────
    model = CNNGRUHealth(input_size=f, hidden_size=128, dropout=0.3)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # ── Train ─────────────────────────────────
    model = train_model(
        parent_dir, model,
        X_train_s, y_train_bal,
        X_val_s,   y_val,
        epochs=200, lr=3e-4
    )

    # ── Evaluate ──────────────────────────────
    preds, states = evaluate_and_map(model, X_test_s, y_test)


if __name__ == "__main__":
    main()