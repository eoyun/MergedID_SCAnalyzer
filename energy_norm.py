#!/usr/bin/env python3
"""Cell-energy normalisation variants for the image input (new; DetectorObjectDataset untouched).

Original image (energy_norm = "none"): per channel tile_to_square(E [GeV]) -> log1p(max(E, 0)).

  total        per channel E_cell / sum(E_cell) of that channel (shape only, no log)
  standardize  per channel (log1p(max(E,0)) - mu_c) / sigma_c, mu/sigma from the training set
               (computed by the trainer, stored in the checkpoint, reused at eval)
  es_scale     ES planes GeV -> MeV (x1000) before log1p; calorimeter unchanged
               (raw ES cells are ~1e-3 GeV, i.e. ~0 after log1p)
  max          per channel E_cell / max(E_cell) of that channel (no log)

Negative cell energies are clipped to 0 in every mode. Empty channels stay 0.
"""
import numpy as np
import torch

from train_resnet_image_classifier import DetectorObjectDataset, tile_to_square

MODES = ("none", "total", "standardize", "es_scale", "max")
ES_SCALE = 1000.0


def channel_stats(raw_handle_getter, channel_keys, rows, max_rows=3000, seed=0):
    """mean / std of log1p(max(E,0)) per channel over up to max_rows (file_idx, obj_idx) rows.
    Tiling repeats every cell the same number of times, so stats on the raw arrays equal the
    stats on the tiled image."""
    rng = np.random.default_rng(seed)
    if len(rows) > max_rows:
        rows = [rows[i] for i in np.sort(rng.choice(len(rows), max_rows, replace=False))]
    s = np.zeros(len(channel_keys)); s2 = np.zeros(len(channel_keys)); n = np.zeros(len(channel_keys))
    for fi, oi in rows:
        raw = raw_handle_getter(fi)
        for c, (_kind, key) in enumerate(channel_keys):
            x = np.log1p(np.clip(np.asarray(raw[key][oi], dtype=np.float64), 0.0, None))
            s[c] += x.sum(); s2[c] += (x * x).sum(); n[c] += x.size
    mu = s / n
    sd = np.sqrt(np.maximum(s2 / n - mu * mu, 1e-12))
    return [float(v) for v in mu], [float(v) for v in sd]


class EnergyNormDataset(DetectorObjectDataset):
    def __init__(self, *args, energy_norm="none", stats=None, **kwargs):
        super().__init__(*args, **kwargs)
        if energy_norm not in MODES:
            raise ValueError(f"energy_norm must be one of {MODES}")
        if any(kind not in ("calo", "es") for kind, _ in self.channel_keys):
            raise ValueError("energy_norm supports calo/es image channels only (include_track=False)")
        self.energy_norm = energy_norm
        self.stats = stats                      # (mu list, sd list) for "standardize"
        if energy_norm == "standardize" and stats is None:
            raise ValueError("standardize needs stats=(mu, sd)")

    def compute_stats(self, max_rows=3000, seed=0):
        rows = list(zip(self.file_idx.tolist(), self.object_idx.tolist()))
        return channel_stats(self._ensure_open, self.channel_keys, rows, max_rows, seed)

    def _norm(self, c, kind, arr):
        arr = np.clip(np.asarray(arr, dtype=np.float32), 0.0, None)
        m = self.energy_norm
        if m == "total":
            t = float(arr.sum())
            return arr / t if t > 0 else arr
        if m == "max":
            t = float(arr.max())
            return arr / t if t > 0 else arr
        if m == "es_scale":
            return np.log1p(arr * ES_SCALE) if kind == "es" else np.log1p(arr)
        if m == "standardize":
            mu, sd = self.stats
            return (np.log1p(arr) - mu[c]) / sd[c]
        return np.log1p(arr)

    def __getitem__(self, index):
        if self.energy_norm == "none":
            return super().__getitem__(index)
        file_idx = int(self.file_idx[index])
        obj_idx = int(self.object_idx[index])
        raw = self._ensure_open(file_idx)
        chans = [tile_to_square(self._norm(c, kind, raw[key][obj_idx]))
                 for c, (kind, key) in enumerate(self.channel_keys)]
        image = np.stack(chans, axis=0).astype(np.float32)
        return {
            "image": torch.from_numpy(image),
            "label": torch.tensor(self.label[index], dtype=torch.float32),
            "weight": torch.tensor(self.weight[index], dtype=torch.float32),
            "pt": torch.tensor(self.pt[index], dtype=torch.float32),
            "file_idx": torch.tensor(file_idx, dtype=torch.int32),
            "object_idx": torch.tensor(obj_idx, dtype=torch.int32),
            "event_idx": torch.tensor(int(self.event_idx[index]), dtype=torch.int32),
            "sample_code": torch.tensor(int(self.sample_code[index]), dtype=torch.int16),
        }
