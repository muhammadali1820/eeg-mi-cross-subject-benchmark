"""Data loading and preprocessing for the PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB).

Left vs right fist motor imagery (runs 4, 8, 12). Events are taken from the MNE annotation
mapping (T1 = left, T2 = right), never hard-coded. Band-pass filtering is applied to the
continuous recording of each subject before epoching, so no statistics are shared across
subjects or trials.
"""

import logging
import os

import mne
import numpy as np
import pandas as pd
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf
from tqdm.auto import tqdm

IMAGERY_RUNS = [4, 8, 12]
EXCLUDED_SUBJECTS = [38, 88, 89, 92, 100, 104]
ALL_SUBJECTS = list(range(1, 110))
L_FREQ, H_FREQ = 8.0, 30.0
TMIN, TMAX = 0.0, 4.0
MONTAGE = "colin27_1005"

mne.set_log_level("ERROR")
logging.getLogger("pooch").setLevel(logging.ERROR)


def load_raw(subject, raw_dir, runs=IMAGERY_RUNS, montage=MONTAGE):
    """Download (if needed) and load the given runs of one subject as a single Raw object."""
    files = eegbci.load_data(subject, runs, path=raw_dir, update_path=False)
    raw = concatenate_raws([read_raw_edf(f, preload=True) for f in files])
    eegbci.standardize(raw)
    raw.set_montage(montage)
    return raw


def make_epochs(raw, tmin=TMIN, tmax=TMAX):
    """Epoch left (T1) and right (T2) imagery trials. Returns (epochs, y) with 0 = left, 1 = right."""
    events, event_id = mne.events_from_annotations(raw)
    epochs = mne.Epochs(raw, events,
                        event_id={"left": event_id["T1"], "right": event_id["T2"]},
                        tmin=tmin, tmax=tmax, baseline=None, preload=True)
    y = (epochs.events[:, 2] == event_id["T2"]).astype(np.int64)
    return epochs, y


def check_subjects(subjects, raw_dir):
    """Report sampling rate and trial count for a list of subjects (used to audit exclusions)."""
    rows = []
    for s in subjects:
        try:
            raw = load_raw(s, raw_dir)
            _, y = make_epochs(raw)
            rows.append({"subject": s, "sfreq": raw.info["sfreq"], "n_trials": len(y), "error": ""})
        except Exception as e:  # report, do not hide, any failure
            rows.append({"subject": s, "sfreq": None, "n_trials": None, "error": type(e).__name__})
    return pd.DataFrame(rows)


def build_dataset(raw_dir, cache_file, subjects=None, l_freq=L_FREQ, h_freq=H_FREQ):
    """Build (or load from cache) the filtered, epoched dataset for all included subjects.

    Returns a dict with X (trials, channels, samples, float32, volts), y, groups (subject id),
    ch_names and sfreq. Raises if sampling rate or channel order differ between subjects.
    """
    if os.path.exists(cache_file):
        d = np.load(cache_file)
        return {"X": d["X"], "y": d["y"], "groups": d["groups"],
                "ch_names": [str(c) for c in d["ch_names"]], "sfreq": float(d["sfreq"])}

    subjects = subjects or [s for s in ALL_SUBJECTS if s not in EXCLUDED_SUBJECTS]
    X_list, y_list, g_list = [], [], []
    ref_ch, sfreq = None, None
    for s in tqdm(subjects, desc="Subjects"):
        raw = load_raw(s, raw_dir)
        raw.filter(l_freq, h_freq, fir_design="firwin")
        epochs, y_s = make_epochs(raw)
        if ref_ch is None:
            ref_ch, sfreq = raw.ch_names, raw.info["sfreq"]
        if raw.info["sfreq"] != sfreq:
            raise ValueError(f"Sampling rate mismatch for subject {s}")
        if raw.ch_names != ref_ch:
            raise ValueError(f"Channel order mismatch for subject {s}")
        X_list.append(epochs.get_data(copy=True).astype(np.float32))
        y_list.append(y_s)
        g_list.append(np.full(len(y_s), s))

    X, y, groups = np.concatenate(X_list), np.concatenate(y_list), np.concatenate(g_list)
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    np.savez(cache_file, X=X, y=y, groups=groups, ch_names=np.array(ref_ch), sfreq=sfreq)
    return {"X": X, "y": y, "groups": groups, "ch_names": list(ref_ch), "sfreq": float(sfreq)}


def scale_trials(X):
    """Divide each trial by its own global standard deviation (all channels and samples).

    Uses no cross-trial statistics, so it cannot leak test information, and it preserves the
    relative power between channels (the C3/C4 ERD contrast), which per-channel z-scoring
    would remove.
    """
    return X / X.std(axis=(1, 2), keepdims=True)
