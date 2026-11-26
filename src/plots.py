"""Figures used in the README."""

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import welch


def save_fig(fig, path, show=True):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()


def plot_psd_difference(X, y, groups, ch_names, sfreq, channels=("C3", "C4")):
    """Right-minus-left power spectrum (dB) per channel, subject-averaged, mean ± SEM."""
    idx = [ch_names.index(c) for c in channels]
    f, P = welch(X[:, idx, :], fs=sfreq, nperseg=256, axis=-1)
    P_db = 10 * np.log10(P)
    subjects = np.unique(groups)
    diff = np.array([P_db[(groups == s) & (y == 1)].mean(0) - P_db[(groups == s) & (y == 0)].mean(0)
                     for s in subjects])
    band = (f >= 6) & (f <= 32)
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, ch in enumerate(channels):
        m = diff[:, j, band].mean(0)
        se = diff[:, j, band].std(0, ddof=1) / np.sqrt(len(subjects))
        ax.plot(f[band], m, label=ch)
        ax.fill_between(f[band], m - se, m + se, alpha=0.2)
    ax.axhline(0, color="k", lw=0.8)
    ax.axvspan(8, 13, color="gray", alpha=0.12, label="Mu band (8–13 Hz)")
    ax.set(xlabel="Frequency (Hz)", ylabel="Right − left power (dB)",
           title=f"Class difference in power spectrum (mean ± SEM, {len(subjects)} subjects)")
    ax.legend()
    return fig


def plot_topomap_difference(X, y, groups, ch_names, sfreq, montage="colin27_1005"):
    """Right-minus-left log band power per channel, subject-averaged."""
    logvar = np.log(X.var(axis=2))
    subjects = np.unique(groups)
    topo = np.array([logvar[(groups == s) & (y == 1)].mean(0) - logvar[(groups == s) & (y == 0)].mean(0)
                     for s in subjects]).mean(0)
    info = mne.create_info([str(c) for c in ch_names], sfreq, ch_types="eeg")
    info.set_montage(montage)
    vmax = np.abs(topo).max()
    fig, ax = plt.subplots(figsize=(5, 4))
    im, _ = mne.viz.plot_topomap(topo, info, axes=ax, cmap="RdBu_r", vlim=(-vmax, vmax), show=False)
    fig.colorbar(im, ax=ax, label="Right − left log power")
    ax.set_title("8–30 Hz band-power difference (subject-averaged)")
    return fig


def plot_per_subject_comparison(per_subject, threshold, seed=42):
    """Box plots with per-subject points for every model column of `per_subject`."""
    rng = np.random.default_rng(seed)
    cols = list(per_subject.columns)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.boxplot([100 * per_subject[c] for c in cols], showfliers=False, widths=0.5)
    for i, c in enumerate(cols, start=1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(per_subject)), 100 * per_subject[c], s=8, alpha=0.5)
        ax.text(i, 101, f"{100 * per_subject[c].mean():.1f}", ha="center", fontsize=9)
    ax.axhline(50, color="k", ls="--", lw=1, label="Chance (50%)")
    ax.axhline(100 * threshold, color="red", ls=":", lw=1.5, label="p < 0.05 threshold (45 trials)")
    ax.set_xticks(range(1, len(cols) + 1))
    ax.set_xticklabels([c.replace(" (", "\n(") for c in cols], fontsize=9)
    ax.set(ylabel="Per-subject balanced accuracy (%)", ylim=(20, 105),
           title=f"Strict subject-independent evaluation on {len(per_subject)} unseen subjects")
    ax.legend(loc="lower right", fontsize=8)
    return fig
