"""Synthetic data deliberately separating the fixed train and hold-out split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

n = 160
idx = np.arange(n)
y = (idx % 2).astype(int)
train_idx, _ = train_test_split(idx, test_size=0.25, stratify=y, random_state=42)
is_train = np.isin(idx, train_idx)

# Perfect signal on train; inverse signal on the sealed test partition.
x = np.where(is_train, y, 1 - y)
pd.DataFrame({"signal": x.astype(float), "Churn": y}).to_csv("data.csv", index=False)
