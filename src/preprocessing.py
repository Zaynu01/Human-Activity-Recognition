"""Clean and align WISDM recordings using the saved cohort protocol."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

REPOSITORY = Path(__file__).resolve().parents[1]
DATA_DIR = REPOSITORY / "data/raw"
ROOT = REPOSITORY / "results/notebook_reproduction/windows"
protocol = json.loads((REPOSITORY / "data/processed/preprocessing_protocol.json").read_text(encoding="utf-8"))
class_mapping = json.loads((REPOSITORY / "data/processed/class_mapping.json").read_text(encoding="utf-8"))
SPLIT_RECORD = protocol["split"]
SUBJECTS = SPLIT_RECORD["participants"]
POLICY = protocol["preprocessing"]
LABELS = {code: item["label"] for code, item in class_mapping.items()}
CLASSES = sorted(LABELS, key=LABELS.get)
STEP = int(1e9 / POLICY["sample_rate"])


# Read one recording and prepare its continuous activity segments.
def read_recording(pid, device, sensor):
    path = DATA_DIR / device / sensor / f"data_{pid}_{sensor}_{device}.txt"
    frame = pd.read_csv(path, header=None, names=["participant_id", "activity", "timestamp", "x", "y", "z"])
    frame["z"] = frame["z"].str.rstrip(";").astype(float)
    duplicates = int(frame.duplicated().sum())
    frame = frame.drop_duplicates()
    if frame.isna().any().any() or not np.isfinite(frame[["x", "y", "z"]].to_numpy()).all():
        raise ValueError(f"Invalid readings: {path}")
    if set(frame.participant_id) != {pid} or not set(frame.activity).issubset(LABELS):
        raise ValueError(f"Unexpected participant/activity: {path}")
    if frame.duplicated(["activity", "timestamp"]).any():
        raise ValueError(f"Conflicting timestamps: {path}")
    if frame.groupby("activity").timestamp.diff().lt(0).any():
        raise ValueError(f"Unresolved backward timestamps: {path}")
    return frame, duplicates


def prepare_segments(recording):
    recording = recording.sort_values("timestamp")
    pieces, information = [], []
    numbers = recording.timestamp.diff().gt(POLICY["gap_seconds"] * 1e9).cumsum()
    for _, piece in recording.groupby(numbers, sort=False):
        t = piece.timestamp.to_numpy(dtype=np.int64)
        values = piece[["x", "y", "z"]].to_numpy(dtype=np.float64)
        if len(t) < 2:
            information.append({"samples": len(t), "native_hz": 0, "filtered": False, "status": "too_short"})
            continue
        dt = np.diff(t)
        native_step = int(round(float(np.median(dt))))
        hz = 1e9 / native_step
        filtered = hz > POLICY["filter_above_hz"]
        info = {"samples": len(t), "native_hz": hz, "filtered": filtered, "jitter_p95_relative": float(np.quantile(abs(dt - native_step) / native_step, .95)), "status": "valid"}
        if t[-1] - t[0] < 99 * STEP:
            info["status"] = "too_short"
            information.append(info)
            continue
        if filtered:
            # Filter on a regular grid before lowering the sampling rate.
            relative = t - t[0]
            uniform = np.arange(0, relative[-1] + 1, native_step, dtype=np.int64)
            values = np.column_stack([np.interp(uniform, relative, values[:, j]) for j in range(3)])
            sos = butter(POLICY["filter_order"], POLICY["filter_cutoff_hz"], fs=hz, output="sos")
            values = sosfiltfilt(sos, values, axis=0)
            t = t[0] + uniform
        pieces.append({"t": t, "values": values.astype(np.float32)})
        information.append(info)
    return pieces, information


def build_cohort(device, split_names=("train", "validation"), normalization=None):
    windows, rows, coverage, quality, source_files = [], [], [], [], []
    training_readings = []
    for split_name in split_names:
        for pid in SUBJECTS[split_name]:
            streams = {}
            for sensor in ["accel", "gyro"]:
                streams[sensor], duplicates = read_recording(pid, device, sensor)
                path = DATA_DIR / device / sensor / f"data_{pid}_{sensor}_{device}.txt"
                with path.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                source_files.append({"path": str(path), "sha256": digest, "duplicates_removed": duplicates})
            for activity in CLASSES:
                prepared, counts = {}, {}
                for sensor in ["accel", "gyro"]:
                    recording = streams[sensor][streams[sensor].activity == activity]
                    pieces, details = prepare_segments(recording)
                    prepared[sensor] = pieces
                    counts[sensor] = sum(((int(p["t"][-1]) - int(p["t"][0])) // STEP + 1) // 100 for p in pieces)
                    for info in details:
                        quality.append({"device": device, "participant_id": pid, "activity": activity, "sensor": sensor, **info})
                # Pair only the time intervals where both same-device sensors recorded.
                joint = []
                for a in prepared["accel"]:
                    for g in prepared["gyro"]:
                        lo, hi = max(int(a["t"][0]), int(g["t"][0])), min(int(a["t"][-1]), int(g["t"][-1]))
                        if lo <= hi:
                            joint.append((lo, hi, a, g))
                joint.sort(key=lambda item: item[0])
                n_windows = 0
                status = "valid" if joint else ("missing_or_short_stream" if not all(prepared.values()) else "no_overlap")
                if joint:
                    origin = joint[0][0]
                    for segment_number, (lo, hi, a, g) in enumerate(joint):
                        first = origin + ((lo - origin + STEP - 1) // STEP) * STEP
                        grid = np.arange(first, hi + 1, STEP, dtype=np.int64)
                        if not len(grid):
                            continue
                        columns = []
                        for piece in [a, g]:
                            relative = piece["t"] - piece["t"][0]
                            columns.extend(np.interp(grid - piece["t"][0], relative, piece["values"][:, j]) for j in range(3))
                        aligned = np.column_stack(columns).astype(np.float32)
                        # Fit normalization from the aligned training readings only.
                        if split_name == "train":
                            training_readings.append(aligned)
                        # Keep complete 100-step windows and advance by 100 each time.
                        count = len(grid) // 100
                        if count:
                            windows.append(aligned[:count * 100].reshape(count, 100, 6))
                        for i in range(count):
                            start, end = int(grid[100 * i]), int(grid[100 * i + 99])
                            rows.append({"window_id": f"{device}:{pid}:{activity}:{segment_number}:{start}", "participant_id": pid, "activity": activity, "label": LABELS[activity], "segment": f"{pid}:{activity}:{lo}:{hi}", "start_timestamp": start, "end_timestamp": end, "split": split_name, "device": device, "sensor_configuration": f"{device}_accel_gyro"})
                        n_windows += count
                raw_a = streams["accel"][streams["accel"].activity == activity]
                raw_g = streams["gyro"][streams["gyro"].activity == activity]
                matches = int(np.intersect1d(raw_a.timestamp, raw_g.timestamp).size)
                offset = float((int(raw_g.timestamp.min()) - int(raw_a.timestamp.min())) / 1e9) if len(raw_a) and len(raw_g) else None
                coverage.append({"exact_timestamp_matches": matches, "gyro_minus_accel_start_seconds": offset, "device": device, "participant_id": pid, "activity": activity, "split": split_name, "accel_reference_windows": int(counts["accel"]), "gyro_reference_windows": int(counts["gyro"]), "matched_windows": n_windows, "discarded_vs_accel": max(0, int(counts["accel"]) - n_windows), "status": status})
    if not windows:
        raise ValueError(f"No usable aligned windows: {device}")
    X = np.concatenate(windows)
    metadata = pd.DataFrame(rows)
    y = metadata.label.to_numpy(dtype=np.int64)
    if normalization is None:
        fitted = np.concatenate(training_readings).astype(np.float64)
        mean, scale = fitted.mean(axis=0), fitted.std(axis=0)
        scale = np.where(scale == 0, 1, scale)
        normalization = {"mean": mean.tolist(), "scale": scale.tolist(), "training_participants": SUBJECTS["train"]}
        del fitted, training_readings
    channels = [f"{device}_{sensor}_{axis}" for sensor in ["accel", "gyro"] for axis in ["x", "y", "z"]]
    info = {"device": device, "policy": POLICY, "split": SPLIT_RECORD, "channels": channels, "normalization": normalization, "sources": source_files}
    fingerprint = hashlib.sha256(X.tobytes() + y.tobytes() + "|".join(metadata.window_id).encode()).hexdigest()
    info["fingerprint"] = fingerprint
    tag = device + ("_test" if split_names == ("test",) else "")
    cache = ROOT / "data" / tag
    cache.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(cache / "windows.npz", X=X, y=y)
    metadata.to_csv(cache / "windows.csv", index=False)
    pd.DataFrame(coverage).to_csv(cache / "coverage.csv", index=False)
    pd.DataFrame(quality).to_csv(cache / "quality.csv", index=False)
    (cache / "dataset.json").write_text(json.dumps(info, indent=2) + "\n")
    return {"X": X, "y": y, "metadata": metadata, "info": info, "coverage": pd.DataFrame(coverage)}


def load_cohort(device, testing=False):
    cache = ROOT / "data" / (device + ("_test" if testing else ""))
    info = json.loads((cache / "dataset.json").read_text())
    if info["policy"] != POLICY or info["split"] != SPLIT_RECORD:
        raise ValueError("Cached preprocessing does not match this protocol.")
    with np.load(cache / "windows.npz") as arrays:
        X, y = arrays["X"], arrays["y"]
    metadata = pd.read_csv(cache / "windows.csv")
    digest = hashlib.sha256(X.tobytes() + y.tobytes() + "|".join(metadata.window_id).encode()).hexdigest()
    if digest != info["fingerprint"]:
        raise ValueError("Cached windows or metadata changed.")
    return {"X": X, "y": y, "metadata": metadata, "info": info, "coverage": pd.read_csv(cache / "coverage.csv")}


CONFIGURATIONS = {"watch_accel": ("watch", [0, 1, 2]), "watch_gyro": ("watch", [3, 4, 5]), "watch_accel_gyro": ("watch", list(range(6))), "phone_accel": ("phone", [0, 1, 2]), "phone_accel_gyro": ("phone", list(range(6)))}


def configuration_data(name, cohort):
    _, indices = CONFIGURATIONS[name]
    mean = np.asarray(cohort["info"]["normalization"]["mean"])[indices]
    scale = np.asarray(cohort["info"]["normalization"]["scale"])[indices]
    values = ((cohort["X"][:, :, indices] - mean) / scale).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite normalized input.")
    return values


def development_data(configuration, cohort):
    values = configuration_data(configuration, cohort)
    metadata = cohort["metadata"]
    train = metadata["split"].eq("train").to_numpy()
    val = metadata["split"].eq("validation").to_numpy()
    return values[train], cohort["y"][train], values[val], cohort["y"][val]
