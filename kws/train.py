from pathlib import Path
import argparse
import csv
import json
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .dataset import LABELS, splits, load, synthetic

def train_and_evaluate(data, out: Path, mode: str):
    out.mkdir(parents=True, exist_ok=True)
    train_x, train_y = data["train"]
    val_x, val_y = data["val"]
    test_x, test_y = data["test"]
    scores = []
    for c in (0.1, 1.0, 10.0):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000, random_state=17))
        clf.fit(train_x, train_y)
        scores.append((f1_score(val_y, clf.predict(val_x), average="macro"), c, clf))
    score, c, model = max(scores, key=lambda x: (x[0], -x[1]))
    pred = model.predict(test_x)
    result = {"mode": mode, "model": "logistic_regression", "selected_C": c,
              "validation_macro_f1": float(score),
              "test_accuracy": float(accuracy_score(test_y, pred)),
              "test_macro_f1": float(f1_score(test_y, pred, average="macro")),
              "sample_counts": {name: len(y) for name, (_, y) in data.items()}}
    (out/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    with (out/"confusion.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["actual/predicted", *LABELS])
        writer.writerows([[label, *row] for label,row in zip(LABELS, confusion_matrix(test_y,pred,labels=LABELS))])
    joblib.dump({"model":model, "mode":mode}, out/"model.joblib")
    return result

def main():
    parser = argparse.ArgumentParser(description="Train a small keyword-spotting baseline.")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--limit", type=int, default=300, help="Maximum examples per class per split")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.synthetic == (args.data is not None):
        parser.error("Choose exactly one of --synthetic and --data")
    data = synthetic() if args.synthetic else {k: load(v) for k,v in splits(args.data,args.limit).items()}
    print(json.dumps(train_and_evaluate(data,args.out,"synthetic_tones" if args.synthetic else "speech_commands"), indent=2))

if __name__ == "__main__":
    main()
