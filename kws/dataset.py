"""Use the distributed speaker-independent split files, never random clip splitting."""
from pathlib import Path
import numpy as np
from .audio import read_wav, features, RATE

COMMANDS = ("go", "stop", "left", "right", "yes", "no")
LABELS = (*COMMANDS, "unknown")

def splits(root: Path, limit: int, seed: int = 17):
    root = Path(root)
    if limit < 1:
        raise ValueError("limit must be positive")
    val = set((root/"validation_list.txt").read_text().splitlines())
    test = set((root/"testing_list.txt").read_text().splitlines())
    if val & test:
        raise ValueError("Overlapping official split files")
    groups = {s: {k: [] for k in LABELS} for s in ("train", "val", "test")}
    for p in sorted(root.glob("*/*.wav")):
        if p.parent.name.startswith("_"):
            continue
        rel = p.relative_to(root).as_posix()
        split = "val" if rel in val else "test" if rel in test else "train"
        label = p.parent.name if p.parent.name in COMMANDS else "unknown"
        groups[split][label].append(p)
    rng = np.random.default_rng(seed)
    output = {}
    for split, labels in groups.items():
        rows = []
        for label, paths in labels.items():
            if not paths:
                raise ValueError(f"No {label} examples in {split}")
            indices = rng.permutation(len(paths))[:limit]
            rows.extend((paths[i], label) for i in indices)
        output[split] = rows
    return output

def load(rows):
    x = np.stack([features(read_wav(p)) for p, _ in rows])
    return x, np.array([label for _, label in rows])

def synthetic(seed=17, n=16):
    """Toy tones to exercise the pipeline. Not human speech."""
    rng = np.random.default_rng(seed)
    output = {}
    t = np.arange(RATE) / RATE
    for name in ("train", "val", "test"):
        xs, ys = [], []
        for i, label in enumerate(LABELS):
            for _ in range(n):
                noise = rng.normal(0, 0.06, RATE)
                f = 230 + i * 230 + rng.normal(0, 20)
                signal = noise if label == "unknown" else (
                    np.sin(2*np.pi*f*t)*np.hanning(RATE)*0.45 + noise)
                xs.append(features(signal))
                ys.append(label)
        output[name] = np.stack(xs), np.array(ys)
    return output
