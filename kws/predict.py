import argparse
import json
import time
from pathlib import Path
import joblib
from .audio import read_wav, features

def main():
    p = argparse.ArgumentParser()
    p.add_argument("wav", type=Path)
    p.add_argument("--model", type=Path, default=Path("runs/model.joblib"))
    p.add_argument("--threshold", type=float, default=0.0)
    a = p.parse_args()
    if not 0 <= a.threshold <= 1:
        p.error("threshold must be between zero and one")
    bundle = joblib.load(a.model)  # Only load locally trained, trusted files.
    model = bundle["model"]
    t = time.perf_counter()
    probabilities = model.predict_proba(features(read_wav(a.wav))[None,:])[0]
    idx = int(probabilities.argmax())
    confidence = float(probabilities[idx])
    label = str(model.classes_[idx]) if confidence >= a.threshold else "unknown"
    print(json.dumps({"label": label, "confidence": confidence,
                      "mode": bundle["mode"], "elapsed_ms": round((time.perf_counter()-t)*1000,3)}, indent=2))
if __name__ == "__main__":
    main()
