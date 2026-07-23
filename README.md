# DroneSniffers

[![DroneSniffers banner](images/banner.gif)](images/banner.gif)

Audio-based drone classification system built for a national defence hackathon — identifies drone type from acoustic signature alone, achieving 70% accuracy and placing 4th out of 87 teams.

Given a `.wav` recording of a drone in flight, the pipeline extracts a fixed-length feature vector (MFCCs + deltas, spectral centroid/bandwidth/rolloff, zero-crossing rate, RMS energy) and feeds it to a gradient-boosted classifier trained to distinguish between 10 drone types by manufacturer (General Atomics, Parrot, AeroVironment, Skydio, Baykar, Autel Robotics, Northrop Grumman, Holy Stone, Elbit Systems, Wingtra).

## How it works

1. **Feature extraction** ([src/features.py](src/features.py)) — loads audio with `librosa`, computes MFCCs (20 coefficients + delta), spectral centroid, bandwidth, rolloff, zero-crossing rate, and RMS energy, then aggregates each over time (mean + std) into one feature vector per clip.
2. **Training** ([src/train.py](src/train.py)) — loads labeled `.wav` files from `data/train/<class>/`, encodes labels, and trains a `CatBoostClassifier` (500 iterations, depth 10), validated with stratified 5-fold cross-validation.
3. **Inference** ([src/predict_test.py](src/predict_test.py)) — runs the trained model over `data/test/*.wav`, writing predicted drone type and per-class confidence scores to a CSV.

## Usage

```bash
pip install -r requirements.txt

# Train on data/train/<class>/*.wav
python -m src.train --train_dir data/train --models_dir models

# Predict on data/test/*.wav
python -m src.predict_test --test_dir data/test --models_dir models --output_csv submission.csv
```

## Tech stack

Python, librosa, scikit-learn, CatBoost, NumPy/Pandas

## Credits

Built by:
- Rory McCulloch — [github.com/rm-ccu](https://github.com/rm-ccu)
- Abdullah Zubair — [github.com/zahinabrer5](https://github.com/zahinabrer5)
- Daniel Kisenko — [github.com/danielkisenko1](https://github.com/danielkisenko1)
- Samuel Li — [linkedin.com/in/sam-you-li](https://www.linkedin.com/in/sam-you-li/)

## License

MIT — see [LICENSE](LICENSE).
