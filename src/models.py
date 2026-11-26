"""Decoders and channel subsets used in the benchmark."""

import re

import torch
from mne.decoding import CSP
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

try:
    from braindecode.models import EEGNet as EEGNetModel
except ImportError:  # older braindecode versions
    from braindecode.models import EEGNetv4 as EEGNetModel


def make_chance():
    return DummyClassifier(strategy="most_frequent")


def make_csp_lda(n_components=6):
    """Common Spatial Patterns (Ledoit-Wolf regularised) + log-variance + LDA."""
    return make_pipeline(CSP(n_components=n_components, reg="ledoit_wolf", log=True),
                         LinearDiscriminantAnalysis())


def make_riemannian():
    """OAS covariances -> Riemannian tangent space -> logistic regression."""
    return make_pipeline(Covariances(estimator="oas"),
                         TangentSpace(metric="riemann"),
                         LogisticRegression(max_iter=1000))


def build_eegnet(n_chans, n_times, seed, device="cpu", n_outputs=2):
    """EEGNet (braindecode implementation, default hyperparameters)."""
    torch.manual_seed(seed)
    return EEGNetModel(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times).to(device)


def channel_group(name):
    """Coarse grouping used in the first control analysis."""
    n = name.upper()
    if n.startswith(("FC", "CP")) or re.fullmatch(r"C(\d+|Z)", n):
        return "motor"
    if (n.startswith(("FP", "AF", "PO", "IZ")) or re.fullmatch(r"F(\d+|Z)", n)
            or re.fullmatch(r"O(\d+|Z)", n)):
        return "eye_visual"
    return "other"


def channel_group_fine(name):
    """Finer split of the non-motor channels used in the follow-up control analysis."""
    n = name.upper()
    if n.startswith(("FP", "AF")):
        return "ocular_prefrontal"
    if n.startswith(("PO", "IZ")) or re.fullmatch(r"O(\d+|Z)", n):
        return "parieto_occipital"
    return None


def channel_indices(ch_names, group, fine=False):
    fn = channel_group_fine if fine else channel_group
    return [i for i, c in enumerate(ch_names) if fn(str(c)) == group]
