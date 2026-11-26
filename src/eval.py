"""Evaluation protocols, EEGNet training and statistics."""

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import binom, wilcoxon
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from statsmodels.stats.multitest import multipletests

from .models import build_eegnet

N_FOLDS = 5


# ---------------------------------------------------------------- splits
def subject_folds(X, y, groups, n_splits=N_FOLDS):
    """Strict subject-independent folds (GroupKFold, groups = subject). Asserts no overlap."""
    splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    for tr, te in splits:
        assert not set(groups[tr]) & set(groups[te]), "Subject overlap between train and test"
    return splits


def leaky_folds(X, y, n_splits=N_FOLDS, seed=42):
    """Deliberately WRONG trial-level split over pooled trials (used only for the leakage study)."""
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y))


def split_validation(train_idx, groups, protocol, seed, val_fraction=0.1):
    """Hold out validation subjects (strict) or validation trials (leaky) from a training fold."""
    rng = np.random.default_rng(seed)
    if protocol == "strict":
        train_subjects = np.unique(groups[train_idx])
        n_val = int(round(val_fraction * len(train_subjects)))
        val_subjects = rng.choice(train_subjects, size=n_val, replace=False)
        is_val = np.isin(groups[train_idx], val_subjects)
    else:
        is_val = rng.random(len(train_idx)) < val_fraction
    return train_idx[~is_val], train_idx[is_val]


# ---------------------------------------------------------------- metrics
def chance_threshold(n_trials, alpha=0.05):
    """Smallest accuracy significantly above 50% for n_trials (one-sided binomial test)."""
    return (binom.ppf(1 - alpha, n_trials, 0.5) + 1) / n_trials


def per_subject_bal_acc(y, pred, groups):
    return pd.Series({int(s): balanced_accuracy_score(y[groups == s], pred[groups == s])
                      for s in np.unique(groups)})


def bootstrap_ci(values, n_boot=10000, seed=42):
    """Percentile bootstrap 95% CI of the mean over subjects."""
    v = np.asarray(values)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def paired_tests(per_subject, comparisons):
    """Paired Wilcoxon signed-rank tests on per-subject accuracy, Holm-corrected."""
    rows = []
    for a, b in comparisons:
        d = per_subject[a] - per_subject[b]
        rows.append({"model_a": a, "model_b": b, "mean_diff_pts": 100 * d.mean(),
                     "median_diff_pts": 100 * d.median(), "a_better_pct_subjects": 100 * (d > 0).mean(),
                     "wilcoxon_p": wilcoxon(per_subject[a], per_subject[b]).pvalue})
    df = pd.DataFrame(rows)
    df["p_holm"] = multipletests(df.wilcoxon_p, method="holm")[1]
    df["significant_0.05"] = df.p_holm < 0.05
    return df


# ---------------------------------------------------------------- scikit-learn models
def cross_validate_sklearn(model, X, y, cv_splits):
    """Out-of-fold predictions and fold-level balanced accuracy. Fitting happens per training fold."""
    pred = np.empty_like(y)
    fold_scores = []
    for tr, te in cv_splits:
        pred[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
        fold_scores.append(balanced_accuracy_score(y[te], pred[te]))
    return pred, np.array(fold_scores)


def within_subject(model, X, y, groups, n_splits=5, seed=42):
    """Per-subject models, 5-fold stratified CV on each subject's own trials."""
    scores = {}
    for s in np.unique(groups):
        idx = np.where(groups == s)[0]
        pred = np.empty(len(idx), dtype=y.dtype)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr, te in cv.split(X[idx], y[idx]):
            pred[te] = clone(model).fit(X[idx[tr]], y[idx[tr]]).predict(X[idx[te]])
        scores[int(s)] = balanced_accuracy_score(y[idx], pred)
    return pd.Series(scores)


# ---------------------------------------------------------------- EEGNet
EEGNET_CONFIG = dict(max_epochs=100, patience=15, batch_size=64, lr=1e-3)


@torch.no_grad()
def predict_proba(model, Xg, idx, device):
    model.eval()
    out = [torch.softmax(model(Xg[torch.as_tensor(idx[i:i + 256], device=device)]), dim=1)[:, 1]
           for i in range(0, len(idx), 256)]
    return torch.cat(out).cpu().numpy()


def train_eegnet(Xg, yg, y, fit_idx, val_idx, seed, device, max_epochs=100, patience=15,
                 batch_size=64, lr=1e-3):
    """Train EEGNet with Adam; early stopping on validation balanced accuracy.

    Xg, yg: full data tensors already on `device`. y: numpy labels (for metrics).
    Returns the best model, the learning curve, best validation accuracy and best epoch.
    """
    model = build_eegnet(Xg.shape[1], Xg.shape[2], seed, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    best_acc, best_state, best_epoch, wait, history = -np.inf, None, 0, 0, []
    n_full = len(fit_idx) - len(fit_idx) % batch_size  # drop last incomplete batch (BatchNorm)
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = fit_idx[torch.randperm(len(fit_idx), generator=gen).numpy()][:n_full]
        running = 0.0
        for i in range(0, n_full, batch_size):
            b = torch.as_tensor(order[i:i + batch_size], device=device)
            optimizer.zero_grad()
            loss = loss_fn(model(Xg[b]), yg[b])
            loss.backward()
            optimizer.step()
            running += loss.item() * len(b)
        val_acc = balanced_accuracy_score(
            y[val_idx], (predict_proba(model, Xg, val_idx, device) > 0.5).astype(int))
        history.append({"epoch": epoch, "train_loss": running / n_full, "val_bal_acc": val_acc})
        if val_acc > best_acc:
            best_acc, best_state, best_epoch, wait = val_acc, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, history, best_acc, best_epoch
