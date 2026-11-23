'''
7. Fast Non-Deep-Learning Baseline: MiniRocket + Ridge/XGBoost (Step 2-B & 3)

Rapid sanity check on Oscar CPU/GPU nodes using sktime or aeon (the standard maintained MiniRocket libraries).
'''


# pip install aeon scikit-learn
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import f1_score
import numpy as np

def run_minirocket_baseline(X_train, y_train, X_val, y_val):
    """
    X_train, X_val: numpy arrays of shape [N, 1, L] (continuum-normalized flux)
    """
    rocket = MiniRocket(num_kernels=10_000, random_state=42, n_jobs=-1)
    X_train_feat = rocket.fit_transform(X_train)
    X_val_feat = rocket.transform(X_val)

    clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10), class_weight="balanced")
    clf.fit(X_train_feat, y_train)

    val_preds = clf.predict(X_val_feat)
    macro_f1 = f1_score(y_val, val_preds, average="macro")
    print(f"MiniRocket + Ridge Validation Macro-F1: {macro_f1:.4f}")
    return macro_f1
