import argparse
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold
from joblib import dump

from src.features import extract_features_from_file


def load_training_data(train_dir: Path):
    """
    train_dir/
      class0/
        *.wav
      class1/
        *.wav
      ...
    """
    X = []
    y = []

    for class_dir in sorted(train_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        label = class_dir.name  # e.g. "drone0"
        for wav_path in class_dir.glob("*.wav"):
            print(f"[INFO] Processing {wav_path}")
            feats, _ = extract_features_from_file(wav_path)
            X.append(feats)
            y.append(label)

    X = np.vstack(X)
    y = np.array(y)
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", type=str, default="data/train")
    parser.add_argument("--models_dir", type=str, default="models")
    args = parser.parse_args()

    train_dir = Path(args.train_dir)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Loading training data...")
    X, y = load_training_data(train_dir)

    print(f"[INFO] Loaded {X.shape[0]} samples, feature dim = {X.shape[1]}")

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # # Define model
    # rf = CatBoostClassifier(
    #     n_estimators=400,
    #     max_depth=None,
    #     n_jobs=-1,
    #     class_weight="balanced_subsample",
    #     random_state=42,
    # )

    # # Optional: cross-validation to see how good it is
    # cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # scores = cross_val_score(rf, X, y_enc, cv=cv, n_jobs=-1)
    # print(f"[INFO] CV accuracy: mean={scores.mean():.3f}, std={scores.std():.3f}")

    # # Train on full data
    # print("[INFO] Fitting final model on full training set...")
    # rf.fit(X, y_enc)

    # # Save model and label encoder
    # model_path = models_dir / "rf_drone_model.joblib"
    # le_path = models_dir / "label_encoder.joblib"

    # dump(rf, model_path)

    # Define CatBoost model (sklearn-style)
    cb = CatBoostClassifier(
        iterations=500,
        depth=10,
        learning_rate=0.05,
        loss_function="MultiClass",
        verbose=False,
        random_state=42,
        task_type="CPU",
        thread_count=8
    )

    # Optional: cross-validation to see how good it is
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(cb, X, y_enc, cv=cv, n_jobs=-1)
    print(f"[INFO] CV accuracy (CatBoost): mean={scores.mean():.3f}, std={scores.std():.3f}")

    # Train on full data
    print("[INFO] Fitting final CatBoost model on full training set...")
    cb.fit(X, y_enc)

    # Save model and label encoder
    model_path = models_dir / "catboost_drone_model.joblib"
    le_path = models_dir / "label_encoder.joblib"

    dump(cb, model_path)

    dump(le, le_path)

    print(f"[INFO] Saved model to {model_path}")
    print(f"[INFO] Saved label encoder to {le_path}")


if __name__ == "__main__":
    main()
