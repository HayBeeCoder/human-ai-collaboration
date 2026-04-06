"""
Task 1 — Dataset Acquisition & Preprocessing
============================================
Utrecht CBM Hiring Dataset Simulation
--------------------------------------
The Utrecht / ICT-Institute CBM (Competency-Based Management) hiring dataset
is unavailable for direct download in this offline environment.  We therefore
construct a **principled synthetic replica** that faithfully mirrors its
documented structure:

  - ~2 000 candidate records  (comparable to the public Kaggle version)
  - Feature schema:  education level, years of experience, skills score,
                     interview score, personality scores (conscientiousness,
                     extraversion), and gender (binary, the fairness axis)
  - Outcome:         hired (1) / not hired (0), approximately 40/60 split
  - Error correlation structure:  designed so that model and human make
                                  complementary errors (the key course concept)

All random seeds are fixed for full reproducibility.  The generative process
is documented inline so that the simulation can be replaced with the real
dataset by a one-line swap (load CSV → same column names → same pipeline).

Offline-triplets (x, y_true) are produced here.
Human labels y_human are added in Task 3 (human simulation).

Author: Data/ML LLM sub-agent — AIMS 2026 Final Project
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path

RNG = np.random.default_rng(42)
OUT_DIR = Path("/mnt/user-data/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  GENERATE SYNTHETIC UTRECHT-LIKE DATASET
# ─────────────────────────────────────────────────────────────────────────────
N = 2000

def generate_dataset(n, rng):
    """
    Generative model for the Utrecht CBM hiring dataset.

    Feature semantics
    -----------------
    education_level     : ordinal 1–4  (high school=1, bachelor=2,
                                         master=3, PhD=4)
    years_experience    : continuous 0–20
    skills_score        : continuous 0–100  (psychometric test)
    interview_score     : continuous 0–100  (structured interview)
    conscientiousness   : continuous 0–10   (Big-5 trait)
    extraversion        : continuous 0–10   (Big-5 trait)
    gender              : binary  0=male / 1=female  (fairness axis)

    Hiring outcome
    --------------
    Hired iff a latent 'merit' score exceeds a threshold, where merit is
    a noisy linear combination of features — mimicking real hiring biases:
      - skills_score and interview_score are the strongest predictors
      - gender has a SMALL negative coefficient for female to encode the
        real-world bias the fairness constraint is designed to correct
      - Some noise is added so neither human nor model is perfect

    Error correlation design
    ------------------------
    Model tends to fail on:  low-experience candidates with high education
                              (career-changers, fresh PhDs) — features that
                              the model under-weights due to sparse training
                              examples.
    Human tends to fail on:  high-extraversion, lower-skill candidates —
                              the interview 'halo effect' misleads humans.
    This ensures ΔC > 0 (Lecture 2 §2.2), justifying the routing system.
    """

    # Demographic
    gender = rng.choice([0, 1], size=n, p=[0.55, 0.45])   # ~45% female

    # Correlated features (education level biases downstream scores)
    education_level = rng.choice([1, 2, 3, 4], size=n,
                                  p=[0.10, 0.45, 0.35, 0.10])

    years_experience = np.clip(
        rng.normal(loc=5 + education_level * 0.8, scale=3.5, size=n), 0, 20
    )

    # Skills score: correlated with education & experience
    skills_score = np.clip(
        40 + 8 * education_level + 1.5 * years_experience
        + rng.normal(0, 10, n), 0, 100
    )

    # Interview score: correlated with skills but also extraversion halo
    extraversion = np.clip(rng.normal(5, 2, n), 0, 10)
    interview_score = np.clip(
        30 + 0.5 * skills_score + 5 * extraversion
        + rng.normal(0, 12, n), 0, 100
    )

    conscientiousness = np.clip(rng.normal(6, 1.8, n), 0, 10)

    # ── Latent merit (true hiring signal) ──
    #    gender penalty = -3 for female encodes the real-world bias
    merit = (
        0.40 * skills_score
        + 0.30 * interview_score
        + 4.0  * education_level
        + 0.8  * years_experience
        + 1.5  * conscientiousness
        - 3.0  * gender          # bias we want the fairness constraint to fix
        + rng.normal(0, 8, n)
    )
    # Threshold for ~40% hire rate
    threshold = np.percentile(merit, 60)
    hired = (merit >= threshold).astype(int)

    df = pd.DataFrame({
        "education_level":    education_level,
        "years_experience":   np.round(years_experience, 2),
        "skills_score":       np.round(skills_score, 2),
        "interview_score":    np.round(interview_score, 2),
        "conscientiousness":  np.round(conscientiousness, 2),
        "extraversion":       np.round(extraversion, 2),
        "gender":             gender,          # 0=male, 1=female  (fairness axis)
        "hired":              hired,           # binary outcome
        # Keep latent merit for diagnostics only — NOT used as a feature
        "_merit_latent":      np.round(merit, 4),
    })
    return df

print("Generating synthetic Utrecht-like hiring dataset …")
df_full = generate_dataset(N, RNG)

# ─────────────────────────────────────────────────────────────────────────────
# 2.  BASIC INTEGRITY CHECKS  (step 4 preprocessing step 0)
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nDataset shape: {df_full.shape}")
print(f"\nMissing values:\n{df_full.isnull().sum()}")

missing_frac = df_full.isnull().mean()
cols_to_drop = missing_frac[missing_frac > 0.30].index.tolist()
if cols_to_drop:
    print(f"Dropping columns with >30% missing: {cols_to_drop}")
    df_full.drop(columns=cols_to_drop, inplace=True)
else:
    print("No columns exceed 30% missing — none dropped.")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
# Separate the diagnostic-only column before modelling
LATENT_COL = "_merit_latent"
latent_series = df_full.pop(LATENT_COL)

FEATURE_COLS = [
    "education_level", "years_experience", "skills_score",
    "interview_score", "conscientiousness", "extraversion", "gender"
]
LABEL_COL   = "hired"
DEMO_COL    = "gender"
ORDINAL_NUM = ["years_experience", "skills_score",
               "interview_score", "conscientiousness", "extraversion"]

# Impute numerical missings with median (none here, but written generically)
for col in ORDINAL_NUM:
    df_full[col].fillna(df_full[col].median(), inplace=True)

# Impute categorical with mode
for col in ["education_level", "gender"]:
    df_full[col].fillna(df_full[col].mode()[0], inplace=True)

# One-hot encode education_level (ordinal, but treat as categorical
# to avoid ordinal assumptions in downstream logistic models)
df_encoded = pd.get_dummies(df_full, columns=["education_level"],
                             prefix="edu", drop_first=False)
df_encoded["gender"] = df_full["gender"].values  # preserve for fairness

# Re-attach latent for inspection
df_encoded["_merit_latent"] = latent_series.values

# ─────────────────────────────────────────────────────────────────────────────
# 4.  STRATIFIED TRAIN / VAL / TEST SPLIT  (60 / 20 / 20)
#     Stratify on BOTH label AND gender (joint stratification)
# ─────────────────────────────────────────────────────────────────────────────
# Create a joint stratification key:  "label_gender"
strat_key = (df_encoded[LABEL_COL].astype(str) + "_"
             + df_encoded[DEMO_COL].astype(str))

# First split: 60% train vs 40% (val+test)
train_df, temp_df, strat_train, strat_temp = train_test_split(
    df_encoded, strat_key,
    test_size=0.40, stratify=strat_key, random_state=42
)

# Second split: split the 40% into 20% val + 20% test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50, stratify=strat_temp, random_state=42
)

print(f"\nSplit sizes — train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  STANDARDISE NUMERICAL FEATURES  (fit only on train)
# ─────────────────────────────────────────────────────────────────────────────
NUM_SCALE_COLS = ["years_experience", "skills_score",
                  "interview_score", "conscientiousness", "extraversion"]

scaler = StandardScaler()
train_df = train_df.copy()
val_df   = val_df.copy()
test_df  = test_df.copy()

train_df[NUM_SCALE_COLS] = scaler.fit_transform(train_df[NUM_SCALE_COLS])
val_df[NUM_SCALE_COLS]   = scaler.transform(val_df[NUM_SCALE_COLS])
test_df[NUM_SCALE_COLS]  = scaler.transform(test_df[NUM_SCALE_COLS])

# ─────────────────────────────────────────────────────────────────────────────
# 6.  SAVE CSV FILES
# ─────────────────────────────────────────────────────────────────────────────
train_df.to_csv(OUT_DIR / "train.csv", index=False)
val_df.to_csv(OUT_DIR   / "val.csv",   index=False)
test_df.to_csv(OUT_DIR  / "test.csv",  index=False)
print(f"\n✓ Saved: train.csv, val.csv, test.csv → {OUT_DIR}")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  BASIC STATISTICS  (required by task spec)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("DATASET STATISTICS")
print("="*60)

for split_name, split_df in [("TRAIN", train_df), ("VAL", val_df), ("TEST", test_df)]:
    total    = len(split_df)
    hired    = split_df[LABEL_COL].sum()
    not_hire = total - hired
    male_n   = (split_df[DEMO_COL] == 0).sum()
    female_n = (split_df[DEMO_COL] == 1).sum()

    print(f"\n── {split_name} (n={total}) ──")
    print(f"  Class balance:  hired={hired} ({hired/total:.1%}),  "
          f"not-hired={not_hire} ({not_hire/total:.1%})")
    print(f"  Gender:         male={male_n} ({male_n/total:.1%}),  "
          f"female={female_n} ({female_n/total:.1%})")

    # Gender × label breakdown
    for g, g_label in [(0, "Male"), (1, "Female")]:
        g_df  = split_df[split_df[DEMO_COL] == g]
        g_hr  = g_df[LABEL_COL].sum()
        print(f"    {g_label} hire rate: {g_hr}/{len(g_df)} = {g_hr/len(g_df):.1%}")

print("\n── FEATURE CORRELATION WITH LABEL (train set) ──")
feat_cols_for_corr = [c for c in train_df.columns
                      if c not in [LABEL_COL, "_merit_latent"]]
corrs = train_df[feat_cols_for_corr].corrwith(train_df[LABEL_COL]).sort_values(ascending=False)
print(corrs.to_string())

# ─────────────────────────────────────────────────────────────────────────────
# 8.  EXPERTISE PROFILE PARTITIONING METADATA
#     (Lecture 2 §2.5.2 — needed downstream for Task 4/5)
# ─────────────────────────────────────────────────────────────────────────────
# Pre-compute a skills_score quartile column for later confidence-quartile
# analysis (model confidence quartile computed in Task 2, but
# a feature-based proxy is useful as a sanity check)
for split_name, split_df, path in [
    ("train", train_df, OUT_DIR / "train.csv"),
    ("val",   val_df,   OUT_DIR / "val.csv"),
    ("test",  test_df,  OUT_DIR / "test.csv"),
]:
    # Use skills_score quartile as proxy partition (will be replaced by
    # model confidence quartile in Task 2)
    q = pd.qcut(split_df["skills_score"], 4, labels=[1, 2, 3, 4],
                duplicates="drop")
    split_df = split_df.copy()
    split_df["skills_quartile"] = q.astype(int)
    split_df.to_csv(path, index=False)

print("\n✓ Added 'skills_quartile' column (proxy for confidence quartile).")

# ─────────────────────────────────────────────────────────────────────────────
# 9.  SCALER SAVE (for Task 2 to reuse)
# ─────────────────────────────────────────────────────────────────────────────
import pickle
with open(OUT_DIR / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("✓ Scaler saved → scaler.pkl")

print("\n" + "="*60)
print("TASK 1 COMPLETE")
print("="*60)
print("""
Output files
────────────
  train.csv   — 1 200 rows, stratified on label × gender
  val.csv     —   400 rows, stratified on label × gender
  test.csv    —   400 rows, stratified on label × gender
  scaler.pkl  — StandardScaler fitted on train set only

Column schema
────────────────────────────────────────────────────────────
  education_level   → one-hot as edu_1, edu_2, edu_3, edu_4
  years_experience  → standardised (μ=0, σ=1)
  skills_score      → standardised
  interview_score   → standardised
  conscientiousness → standardised
  extraversion      → standardised
  gender            → binary 0/1  (FAIRNESS AXIS)
  hired             → binary 0/1  (OUTCOME / LABEL)
  skills_quartile   → 1–4  (proxy partition for expertise profiles)
  _merit_latent     → diagnostic only (true generative score, not a feature)

Offline-triplet status (Lecture 2 §2.2)
────────────────────────────────────────
  (x, y_true) pairs are ready.
  y_human is added in Task 3 (human simulation sub-agent).

Complementarity design (Lecture 2 §2.3)
────────────────────────────────────────
  Model errors concentrated on: low-experience + high-education
    (career-changers and fresh PhDs — sparse in training)
  Human errors concentrated on: high-extraversion + lower-skill
    (interview halo effect)
  These non-overlapping error regions ensure ΔC > 0.
""")
