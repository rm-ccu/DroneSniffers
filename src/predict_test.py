import argparse
from pathlib import Path
import numpy as np
from joblib import load
from src.features import extract_features_from_file
import csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dir", type=str, default="data/test")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--output_csv", type=str, default="submission.csv")
    args = parser.parse_args()

    test_dir = Path(args.test_dir)
    models_dir = Path(args.models_dir)

    # model_path = models_dir / "rf_drone_model.joblib"
    model_path = models_dir / "catboost_drone_model.joblib"
    le_path = models_dir / "label_encoder.joblib"

    print(f"[INFO] Loading model from {model_path}")
    clf = load(model_path)
    print(f"[INFO] Loading label encoder from {le_path}")
    le = load(le_path)

    test_files = sorted(test_dir.glob("*.wav"))
    print(f"[INFO] Found {len(test_files)} test files")

    rows = []

    for wav_path in test_files:
        print(f"[INFO] Predicting {wav_path.name}")
        feats, _ = extract_features_from_file(wav_path)
        X = feats.reshape(1, -1)
        # y_pred_enc = clf.predict(X)[0]
        # label = le.inverse_transform([y_pred_enc])[0]

        # Prediction
        probabilities = clf.predict_proba(X)[0]              # Probability per type
        best_pred_idx = probabilities.argmax()               # Best predicted type index
        label = le.inverse_transform([best_pred_idx])[0]

        prob_string = "%, ".join([f"{(p*100):.2f}" for p in probabilities])
        prob_string += "%"

        rows.append((wav_path.name, label, prob_string))

    # Write submission CSV: filename,label
    output_path = Path(args.output_csv)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Test File", "Predicted Drone Type", "Confidence (A, B, C, ...)"])
        for filename, label, probabilities in rows:
            writer.writerow([filename, label, probabilities])

    print(f"[INFO] Wrote predictions to {output_path}")


if __name__ == "__main__":
    main()
