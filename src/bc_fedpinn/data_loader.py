"""PulseDB v7.3 MAT loader, subject-disjoint splitter, and synthetic waveform generator."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import DT, SEGMENT_LEN_SAMPLES


def _coerce_subject_key(val: object) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", "replace")
    if isinstance(val, np.ndarray):
        if val.size == 1:
            return _coerce_subject_key(val.item())
        return "|".join(_coerce_subject_key(e) for e in val.flat)
    return str(val).strip()


def _extract_subject_ids(sub: Dict[str, object], filename: str, n_total: int) -> np.ndarray:
    subj_raw = None
    chosen = ""
    for candidate in ("SubjectID", "CaseID", "subjectID", "subject_id", "caseID", "Subject", "ID"):
        if candidate in sub:
            subj_raw = sub[candidate]
            chosen = candidate
            break
    if subj_raw is None:
        raise ValueError(f"No subject ID field found in {filename}. Keys: {list(sub.keys())}")

    seen: Dict[str, int] = {}
    ids: List[int] = []
    iterable = subj_raw.flat if isinstance(subj_raw, np.ndarray) else subj_raw  # type: ignore[attr-defined]
    for item in iterable:  # type: ignore[union-attr]
        key = _coerce_subject_key(item)
        if key not in seen:
            seen[key] = len(seen)
        ids.append(seen[key])

    ratio = len(seen) / max(n_total, 1)
    if ratio > 0.95:
        raise ValueError(
            f"Field '{chosen}' yielded {len(seen)} unique IDs across {n_total} segments "
            f"({ratio:.1%}), violating multi-segment subject grouping."
        )
    return np.asarray(ids, dtype=np.int64)


def load_subset_file(path: str | Path, field: str = "Subset") -> Dict[str, np.ndarray]:
    """Load a PulseDB MATLAB v7.3 subset file and verify subject-disjoint grouping."""
    from mat73 import loadmat

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"PulseDB file not found: {file_path}. See data/README.md or run `make smoke`."
        )
    raw = loadmat(str(file_path))
    sub = raw[field]
    sig = sub["Signals"]
    if isinstance(sig, list):
        sig = np.stack([np.asarray(s) for s in sig], axis=0)
    if sig.shape[-1] == 3:
        sig = np.transpose(sig, (0, 2, 1))

    sbp = np.asarray(sub["SBP"], dtype=np.float32).squeeze()
    dbp = np.asarray(sub["DBP"], dtype=np.float32).squeeze()
    n_total = len(sbp)

    age = np.asarray(sub.get("Age", np.zeros(n_total)), dtype=np.float32).squeeze()
    gender_raw = sub.get("Gender", ["M"] * n_total)
    gender = np.array([1.0 if g == "M" else 0.0 for g in gender_raw], dtype=np.float32)
    height = np.asarray(sub.get("Height", np.zeros(n_total)), dtype=np.float32).squeeze()
    weight = np.asarray(sub.get("Weight", np.zeros(n_total)), dtype=np.float32).squeeze()
    demo = np.nan_to_num(np.stack([age, gender, height, weight], axis=1), nan=0.0)
    subj = _extract_subject_ids(sub, file_path.name, n_total)

    return {
        "signals": sig.astype(np.float32),
        "sbp": sbp,
        "dbp": dbp,
        "subject_id": subj,
        "demographics": demo,
    }


def split_by_subject(
    data: Dict[str, np.ndarray],
    n_sites: int = 5,
    max_segs_per_site: Optional[int] = None,
    seed: int = 0,
) -> List[Dict[str, np.ndarray]]:
    """Deterministic subject-disjoint partition across `n_sites` hospitals."""
    rng = np.random.default_rng(seed)
    subj_array = np.asarray(data["subject_id"])
    unique_subj = sorted(set(subj_array.tolist()), key=str)
    rng.shuffle(unique_subj)
    subj_to_site = {s: i % n_sites for i, s in enumerate(unique_subj)}

    buckets: List[Dict[str, list]] = [{k: [] for k in data} for _ in range(n_sites)]
    for idx, s in enumerate(subj_array.tolist()):
        target = subj_to_site[s]
        for k in data:
            buckets[target][k].append(data[k][idx])

    partitions: List[Dict[str, np.ndarray]] = []
    for b in buckets:
        arr_dict = {k: np.stack(v) if v else np.empty(0) for k, v in b.items()}
        n_seg = len(arr_dict["sbp"])
        if max_segs_per_site is not None and n_seg > max_segs_per_site:
            sel = rng.choice(n_seg, size=max_segs_per_site, replace=False)
            arr_dict = {k: v[sel] for k, v in arr_dict.items()}
        partitions.append(arr_dict)
    return partitions


def pooled_signal_stats(site_pieces: Sequence[Dict[str, np.ndarray]], channel: int) -> Tuple[float, float]:
    """Federated-safe pooled channel mean and std from per-site sufficient statistics."""
    tot_sum, tot_sq, tot_n = 0.0, 0.0, 0
    for piece in site_pieces:
        x = piece["signals"][:, channel, :].astype(np.float64)
        tot_sum += float(x.sum())
        tot_sq += float((x * x).sum())
        tot_n += int(x.size)
    mean = tot_sum / max(tot_n, 1)
    var = max(tot_sq / max(tot_n, 1) - mean * mean, 1e-12)
    return float(mean), float(np.sqrt(var) + 1e-6)


def generate_synthetic_pulsedb(
    n_subjects: int = 50,
    segs_per_subject: int = 8,
    segment_len: int = SEGMENT_LEN_SAMPLES,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Synthesize Windkessel-consistent PPG, ECG, and ABP waveforms for fast smoke tests."""
    rng = np.random.default_rng(seed)
    n_total = n_subjects * segs_per_subject
    t = np.arange(segment_len, dtype=np.float32) * DT

    signals = np.zeros((n_total, 3, segment_len), dtype=np.float32)
    sbp_arr = np.zeros(n_total, dtype=np.float32)
    dbp_arr = np.zeros(n_total, dtype=np.float32)
    subj_arr = np.repeat(np.arange(n_subjects, dtype=np.int64), segs_per_subject)

    idx = 0
    for subj in range(n_subjects):
        base_dbp = float(rng.uniform(55.0, 82.0))
        base_pp = float(rng.uniform(35.0, 62.0))
        hr_hz = float(rng.uniform(1.0, 1.45))
        for _ in range(segs_per_subject):
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            pulse_wave = 0.5 * (1.0 + np.sin(2.0 * np.pi * hr_hz * t + phase)) ** 2
            abp = base_dbp + base_pp * pulse_wave + rng.normal(0.0, 0.6, segment_len)
            ppg = 0.25 + 0.20 * np.roll(pulse_wave, 12) + rng.normal(0.0, 0.015, segment_len)
            ecg = 0.35 + 0.55 * np.exp(-((np.sin(np.pi * hr_hz * t + phase / 2.0)) ** 2) / 0.01)
            signals[idx, 0] = ppg.astype(np.float32)
            signals[idx, 1] = ecg.astype(np.float32)
            signals[idx, 2] = abp.astype(np.float32)
            sbp_arr[idx] = float(np.max(abp))
            dbp_arr[idx] = float(np.min(abp))
            idx += 1

    demo = np.zeros((n_total, 4), dtype=np.float32)
    return {"signals": signals, "sbp": sbp_arr, "dbp": dbp_arr, "subject_id": subj_arr, "demographics": demo}


def build_torch_dataset_and_loader(
    data: Dict[str, np.ndarray],
    batch_size: int = 32,
    shuffle: bool = True,
    ppg_stats: Optional[Tuple[float, float]] = None,
    ecg_stats: Optional[Tuple[float, float]] = None,
    num_workers: Optional[int] = None,
):
    """Construct a standardized PyTorch Dataset and GPU-friendly DataLoader."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    class _PulseDBTorchDataset(Dataset):
        def __init__(self) -> None:
            self.signals = data["signals"]
            self.sbp = data["sbp"]
            self.dbp = data["dbp"]
            self.demo = data["demographics"]
            self.subject_id = data["subject_id"]
            p_st = ppg_stats or (float(self.signals[:, 0].mean()), float(self.signals[:, 0].std()) + 1e-6)
            e_st = ecg_stats or (float(self.signals[:, 1].mean()), float(self.signals[:, 1].std()) + 1e-6)
            self.ppg_stats = p_st
            self.ecg_stats = e_st

        def __len__(self) -> int:
            return int(self.signals.shape[0])

        def __getitem__(self, i: int):
            sig = self.signals[i]
            ppg = (sig[0] - self.ppg_stats[0]) / self.ppg_stats[1]
            ecg = (sig[1] - self.ecg_stats[0]) / self.ecg_stats[1]
            return {
                "ppg": torch.from_numpy(ppg.copy()).float(),
                "ecg": torch.from_numpy(ecg.copy()).float(),
                "abp": torch.from_numpy(sig[2].copy()).float(),
                "sbp": torch.tensor(self.sbp[i], dtype=torch.float32),
                "dbp": torch.tensor(self.dbp[i], dtype=torch.float32),
                "demo": torch.from_numpy(self.demo[i]).float(),
            }

    ds = _PulseDBTorchDataset()
    workers = (min(4, os.cpu_count() or 1) if torch.cuda.is_available() else 0) if num_workers is None else num_workers
    kwargs = {
        "dataset": ds,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
    return ds, DataLoader(**kwargs)
