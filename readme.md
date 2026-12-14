# Random Forest pipeline and features (PPG-DaLiA, wrist)

## Files included

| File                         | What it is                                                                                                                          |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `features_df_final.csv`      | Hand-crafted features for every 8 s window (6,665 rows, 37 columns). These are the RF's inputs.                                     |
| `all_data_cache.pkl`         | Cached raw PPG-DaLiA data for all 15 subjects — raw PPG, ACC, HR arrays. Needed for training the CNN on the same windows. **Stored as 3 parts via Git LFS — see [Getting `all_data_cache.pkl`](#getting-all_data_cachepkl).** |
| `final_model_config.json`    | The Random Forest hyperparameters and feature list.                                                                                 |
| `final_rf_model.joblib`      | The trained Random Forest, fit on all 15 subjects (reference; retrain per LOSO fold for fair comparison).                           |
| `loso_predictions_final.csv` | Per-window RF predictions under 15-fold LOSO, with per-class probabilities. Needed for ensemble averaging. 6,665 rows × 14 columns. |

## Getting `all_data_cache.pkl`

The raw data cache is ~5.4 GB, which is over GitHub's file size limits, so it is split into 3 parts (`all_data_cache.pkl.part_aa`, `_ab`, `_ac`) stored with Git LFS.

1. Install Git LFS (one time):
   ```bash
   brew install git-lfs      # macOS
   git lfs install
   ```
2. Clone the repo (LFS files download automatically):
   ```bash
   git clone https://github.com/Divijaaa/HAR_onset_detection.git
   cd HAR_onset_detection
   ```
   If you cloned before installing Git LFS, run `git lfs pull` to download the parts.
3. Rejoin the parts into the original file:
   ```bash
   cat all_data_cache.pkl.part_* > all_data_cache.pkl
   ```
   On Windows (Command Prompt):
   ```
   copy /b all_data_cache.pkl.part_aa + all_data_cache.pkl.part_ab + all_data_cache.pkl.part_ac all_data_cache.pkl
   ```

## How the windows were made

- Wrist Empatica E4. PPG at 64 Hz (downsampled to 32 Hz for matching ACC), ACC at 32 Hz, HR at 0.5 Hz, PPG at 64 Hz.
- 8 s windows on a 2 s grid (same as yours).
- **Restricted to the first 2 minutes of each labeled activity** (57 windows per segment).
- Activities: 1 sitting, 2 stairs, 3 table soccer, 4 cycling, 5 driving, 6 lunch, 7 walking, 8 working. All 8 are included.
- **S6 is included as a test subject**, even though missing Walking, Working, Lunch break — those classes just produce 0 recall on the S6 fold.

So this is a narrower slice than your 46,763 pure windows — fewer, easier (middle of activities).

## Columns of `features_df_final.csv`

**Metadata (3):**
| Column | Meaning |
|---|---|
| `subject` | S1 … S15 |
| `activity` | activity name (string: Sitting, Working, etc.) |
| `window_idx` | 0 to 56 — position within the 2-minute segment |

**HR features (8):**
| Column | Meaning |
|---|---|
| `hr_mean`, `hr_std`, `hr_slope`, `hr_min`, `hr_max` | Raw HR statistics over the 8 s window |
| `hr_mean_z`, `hr_min_z`, `hr_max_z` | Per-subject z-score of the above, using whole-session mean/std |

HR normalization is **hybrid** (both raw and z-scored features included). Different activities benefit from different normalizations; letting the RF pick per decision works best.

**PPG features (5):**
`ppg_mean`, `ppg_std`, `ppg_range`, `ppg_dom_freq`, `ppg_rhythm`
Last one is spectral peak sharpness in 0.7–3 Hz band (pulse-rate band).

**ACC features (7):**
| Column | Meaning |
|---|---|
| `acc_mag_mean`, `acc_mag_std` | Magnitude statistics |
| `acc_dom_freq` | Dominant ACC frequency (cadence) in 0.3–5 Hz band |
| `acc_rhythm` | Spectral peak sharpness of ACC magnitude |
| `acc_x_std`, `acc_y_std`, `acc_z_std` | Per-axis variability |

ACC is **not normalized per subject** — same reasoning as yours; it removes the orientation cue.

**Intra-subject rank features (7):**
`hr_mean_intra`, `hr_min_intra`, `hr_max_intra`, `ppg_range_intra`, `ppg_std_intra`, `acc_mag_std_intra`, `acc_rhythm_intra`
Each is the percentile rank of that feature within the subject's own session (drift-free personalization signal).

**Wrist orientation (7):**
`acc_x_mean`, `acc_y_mean`, `acc_z_mean` (mean per-axis — captures gravity direction), `tilt_from_z` (angle from vertical in degrees), `acc_x_frac`, `acc_y_frac`, `acc_z_frac` (variance share per axis).

**Temporal context (12):**
For each of `hr_mean`, `hr_mean_z`, `acc_mag_std`, `acc_rhythm`:

- `_lag1` — value in the previous window (2 s earlier)
- `_delta` — current − previous
- `_roll_mean` — rolling mean over the last 15 windows (30 s)

Plus `window_pos` — position within the 2-min segment, 0 to 1.

**Total: 47 model-input features** (8 HR + 5 PPG + 7 ACC + 7 intra + 7 orientation + 12 temporal + 1 position).

## Evaluation used

- **Leave-one-subject-out over all 15 test subjects** (including S6). Each fold trains on 14 subjects, tests on 1.
- Scaling statistics come from the training subjects only (RF doesn't need scaling, but the intra-rank and HR z-score use per-subject session stats that are safe to compute without peeking).
- Metric: Macro F1 per test subject, then the mean over subjects.

## Random Forest config

```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=5,
    class_weight='balanced',
    random_state=42,
)
```

## Results

| Model (47 features, 6,665 windows)      | Macro F1 ± std (LOSO) |
| --------------------------------------- | --------------------- |
| Random Forest (locked config)           | **0.80 ± 0.10**       |
| Transformer on raw PPG + ACC + HR       | 0.62 ± 0.08           |
| Feature-based transformer (47 features) | 0.76 ± 0.10           |

With confidence filter at ≥ 0.5 → 86% accuracy on 76% of windows.
With confidence filter at ≥ 0.7 → 90% accuracy on 48% of windows.

## For the CNN experiment on this data

If training the CNN on these 6,665 windows:

- Use the same LOSO protocol (15 test subjects, including S6)
- Use the fold order S1 → S15 for consistency
- For raw signal input: PPG downsampled to 32 Hz, ACC xyz at 32 Hz = 4 channels × 256 samples per window
- Optionally include HR (upsampled from 0.5 Hz to 32 Hz) as a 5th channel
- Apply per-subject HR z-score before feeding — this matters

## What's different from your pipeline

|              | My setup                                        | Your setup                |
| ------------ | ----------------------------------------------- | ------------------------- |
| Windows      | 6,665 (first 2 min of each activity)            | 46,763 (all pure windows) |
| Features     | 47 (HR, PPG, ACC, intra, orientation, temporal) | 43 ACC-only               |
| S6           | Test subject (with missing-class caveat)        | Training-only             |
| HR included? | Yes, as features                                | No                        |
| LOSO folds   | 15                                              | 14                        |
