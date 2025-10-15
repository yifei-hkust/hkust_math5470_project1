# -*- coding: utf-8 -*-
import os
import re
import gc
import math
import random
import numpy as np
import pandas as pd
from typing import List, Tuple

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

import matplotlib.pyplot as plt

# =====================================================================
# PyTorch
# =====================================================================
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =====================================================================
# Path configuration
# =====================================================================
all_data_path = "/data4/wangyifei_data/wyf_ust/data"
cache_data_path = "data"
png_path = "pngs"
os.makedirs(cache_data_path, exist_ok=True)
os.makedirs(png_path, exist_ok=True)

# Load preprocessed training data
app_train = pd.read_csv(f'{cache_data_path}/app_train_v0.csv')

# =====================================================================
# EDA helpers (与原版一致)
# =====================================================================
def EDA_series(data: pd.Series):
    result = {}
    result['count'] = len(data)
    result['missing_count'] = data.isnull().sum()
    result['missing_rate'] = result['missing_count'] / result['count']
    result['count_unique'] = len(data.value_counts(normalize=True))
    data = data.dropna()
    if data.dtype == 'object':
        result['type'] = 'categorical'
    else:
        result['type'] = 'numeric'
        result['max'] = data.max()
        result['min'] = data.min()
        result['mean'] = data.mean()
        result['std'] = data.std()
        std = data.std() if data.std() != 0 else 1.0
        zscore = (data - data.mean()) / std
        result['outlier_count'] = (zscore.abs() > 6).sum()
        result['outlier_rate'] = result['outlier_count'] / result['count']
    if result['count_unique'] <= 2:
        result['type'] = 'binary'
    return pd.Series(result)

def EDA_df(data: pd.DataFrame):
    result = []
    for column in data.columns.tolist():
        tmp = EDA_series(data[column])
        tmp.name = column
        result.append(tmp)
    result = pd.concat(result, axis=1).T
    columns_result = [
        'type', 'count', 'count_unique', 'max', 'min', 'mean', 'std',
        'missing_count', 'missing_rate', 'outlier_count', 'outlier_rate'
    ]
    return result[columns_result]

# 初步质量分析与列筛除
train_test = EDA_df(app_train)
train_test = train_test.iloc[3:, :]

delet_factor = []
for inx in train_test.index.tolist():
    if train_test.loc[inx]['missing_rate'] > 0.9:
        delet_factor.append(inx)
    if train_test.loc[inx]['count_unique'] <= 1:
        delet_factor.append(inx)
delet_factor = np.unique(delet_factor)
app_train.drop(delet_factor, axis=1, inplace=True)

# =====================================================================
# 对 object 列做数值化尝试
# =====================================================================
print("Data type statistics:")
print(app_train.dtypes.value_counts())

print("\nObject-type columns:")
object_columns = app_train.select_dtypes(include=['object']).columns
print(object_columns.tolist())

for col in object_columns:
    try:
        app_train[col] = pd.to_numeric(app_train[col], errors='raise')
        print(f"Successfully converted column: {col}")
    except ValueError:
        print(f"Column {col} contains non-numeric data and requires special handling")

# =====================================================================
# Torch utilities
# =====================================================================
def seed_everything(seed: int = 2025):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(2025)

class TabDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray = None):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32) if y is not None else None

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.y is None:
            return x
        else:
            return x, self.y[idx]

class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int] = [1024, 512, 256, 128, 64, 32, 16, 8], p_drop: float = 0.25):
        super().__init__()
        layers: List[nn.Module] = []
        d = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(d, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(p_drop),
            ]
            d = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        x = self.backbone(x)
        return self.head(x).squeeze(1)  # logits

def build_model(input_dim: int) -> nn.Module:
    return MLP(input_dim=input_dim, hidden_dims=[1024, 512, 256, 128, 64, 32, 16, 8], p_drop=0.25)

@torch.no_grad()
def evaluate_auc(model, loader, device) -> Tuple[float, np.ndarray]:
    model.eval()
    probs = []
    trues = []
    for batch in loader:
        if isinstance(batch, (tuple, list)):
            x, y = batch
            y = y.to(device, non_blocking=True)
        else:
            x = batch
            y = None
        x = x.to(device, non_blocking=True)
        logits = model(x)
        prob = torch.sigmoid(logits).float().detach().cpu().numpy()
        probs.append(prob)
        if y is not None:
            trues.append(y.detach().cpu().numpy())
    probs = np.concatenate(probs, axis=0)
    auc = float("nan")
    if trues:
        trues = np.concatenate(trues, axis=0)
        auc = roc_auc_score(trues, probs)
    return auc, probs

def train_one_fold(
    X_tr, y_tr, X_val, y_val, X_te,
    epochs=200, batch_size=8192, lr=2e-3, weight_decay=1e-4,
    patience=15, num_workers=64, max_grad_norm=5.0
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 每折单独标准化，避免泄漏
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_val = scaler.transform(X_val)
    X_te = scaler.transform(X_te)

    # NaN -> 0
    X_tr[np.isnan(X_tr)] = 0.0
    X_val[np.isnan(X_val)] = 0.0
    X_te[np.isnan(X_te)] = 0.0

    ds_tr = TabDataset(X_tr, y_tr)
    ds_val = TabDataset(X_val, y_val)
    ds_te = TabDataset(X_te, None)

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=False)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    model = build_model(input_dim=X_tr.shape[1])

    # 多卡
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs via DataParallel")
        model = nn.DataParallel(model)

    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)

    # ✅ 新 API：torch.amp.*
    scaler_amp = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())

    best_auc = -1.0
    best_state = None
    es_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0

        for xb, yb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # ✅ 正确的 AMP 顺序：autocast -> scale(loss).backward() -> scaler.step() -> scaler.update()
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                logits = model(xb)
                loss = criterion(logits, yb)

            scaler_amp.scale(loss).backward()

            # 可选梯度裁剪（放在 unscale_ 之后）
            scaler_amp.unscale_(optimizer)
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            scaler_amp.step(optimizer)
            scaler_amp.update()

            running += loss.item() * xb.size(0)

        # 评估
        val_auc, _ = evaluate_auc(model, dl_val, device)
        scheduler.step(val_auc)
        epoch_loss = running / len(ds_tr)
        print(f"Epoch {epoch:03d} | train_loss={epoch_loss:.5f} | val_auc={val_auc:.6f}")

        # 早停
        if val_auc > best_auc + 1e-6:
            best_auc = val_auc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            es_counter = 0
        else:
            es_counter += 1
            if es_counter >= patience:
                print(f"Early stopping at epoch {epoch} (best AUC {best_auc:.6f})")
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    _, val_probs = evaluate_auc(model, dl_val, device)
    _, test_probs = evaluate_auc(model, dl_te, device)

    return best_auc, val_probs, test_probs

# =====================================================================
# K-Fold 训练（用 MLP 取代 LightGBM）
# =====================================================================
def MLP_KFold(data: pd.DataFrame, num_folds: int = 10, output: bool = True):
    data = data.rename(columns=lambda x: re.sub('[^A-Za-z0-9_]+', '', x))

    train_df = data[data['TARGET'].notnull()].copy()
    test_df  = data[data['TARGET'].isnull()].copy()
    del data
    gc.collect()

    feats = [
        f for f in train_df.columns
        if f not in ['TARGET', 'SK_ID_CURR', 'SK_ID_BUREAU', 'SK_ID_PREV', 'index']
    ]

    train_df[feats] = train_df[feats].astype(np.float32)
    test_df[feats]  = test_df[feats].astype(np.float32)

    X = train_df[feats].values
    y = train_df['TARGET'].astype(np.float32).values
    X_test = test_df[feats].values

    folds = KFold(n_splits=num_folds, shuffle=True, random_state=2025)

    oof = np.zeros(train_df.shape[0], dtype=np.float32)
    sub = np.zeros(test_df.shape[0], dtype=np.float32)

    for fold, (tr_idx, val_idx) in enumerate(folds.split(X, y), start=1):
        print(f"\n========== Fold {fold}/{num_folds} ==========")
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        best_auc, val_probs, test_probs = train_one_fold(
            X_tr, y_tr, X_val, y_val, X_test,
            epochs=200, batch_size=8192, lr=2e-3, weight_decay=1e-4,
            patience=15, num_workers=8
        )
        oof[val_idx] = val_probs
        sub += test_probs / num_folds
        print(f"Fold {fold:2d} AUC : {best_auc:.6f}")

        torch.cuda.empty_cache()
        gc.collect()

    full_auc = roc_auc_score(y, oof)
    print(f"\nFull AUC score {full_auc:.6f}")

    if output:
        test_df_out = test_df[['SK_ID_CURR']].copy()
        test_df_out['TARGET'] = sub
        test_df_out[['SK_ID_CURR', 'TARGET']].to_csv(f'{cache_data_path}/nn_v0.csv', index=False)
        print(f"Saved test predictions to {cache_data_path}/nn_v0.csv")

    return oof

# =====================================================================
# Run
# =====================================================================
if __name__ == "__main__":
    oof_preds = MLP_KFold(app_train, num_folds=10, output=True)
    pd.DataFrame(oof_preds, columns=['oof_pred']).to_csv(f'{cache_data_path}/nn_cv_Preds_v0.csv', index=False)
    print(f"Saved OOF predictions to {cache_data_path}/nn_cv_Preds_v0.csv")
