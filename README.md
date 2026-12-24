# ❤️ CardioSense AI — Heart Disease Prediction

> A production-grade, interpretable machine-learning system for cardiovascular risk stratification — built as a college final-year / internship project.

---

## 📁 Project Structure

```
HEART_DISEASE/
├── data/
│   └── heart.csv               ← Cleveland dataset (place here)
├── models/                     ← Auto-created by train_model.py
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── metrics.json
├── logs/                       ← Auto-created
│   └── app.log
├── utils/
│   ├── __init__.py
│   ├── document_loader.py      ← Data loading & cleaning
│   ├── chunker.py              ← Preprocessing, scaling, SMOTE
│   ├── embedder.py             ← Model training, SHAP
│   ├── retriever.py            ← Load saved artifacts
│   └── validator.py            ← Input validation
├── app.py                      ← Streamlit UI
├── train_model.py              ← Standalone training script
├── config.py                   ← All constants & env loading
├── test_validation.py          ← 5-test suite
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Quick Start

### Step 1 — Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Configure environment
```bash
cp .env.example .env
# Edit .env if you want to change DATA_PATH, MODEL_DIR, etc.
```

### Step 4 — Place your dataset
```
data/heart.csv     ← The Cleveland Heart Disease CSV
```
Download from: https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci

### Step 5 — Train the model (**do this before running the app**)
```bash
python train_model.py
```
Expected output:
```
✅  Config check passed.
✅  Dataset loaded: 303 rows × 12 cols
✅  Preprocessing done: X_train=(…) | X_test=(…)
✅  Scaler saved → models/scaler.pkl
✅  Training complete in X.Xs
    Best model    : XGBoost
    Test ROC-AUC  : 0.9XXX
    ...
🚀  Training complete! Now run:  streamlit run app.py
```

### Step 6 — Run tests
```bash
python test_validation.py
```
All 5 tests should show ✅ PASS.

### Step 7 — Launch the app
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## 🔧 Configuration

All configuration lives in `config.py` and is loaded from `.env`:

| Variable       | Default          | Description                         |
|----------------|------------------|-------------------------------------|
| `DATA_PATH`    | `data/heart.csv` | Path to the raw CSV dataset         |
| `MODEL_DIR`    | `models`         | Directory for saved artifacts       |
| `LOG_LEVEL`    | `INFO`           | Logging verbosity                   |
| `RANDOM_SEED`  | `42`             | Reproducibility seed                |
| `TEST_SIZE`    | `0.2`            | Train/test split fraction           |
| `CV_FOLDS`     | `10`             | Stratified K-Fold CV folds          |

Check config: `python -c "import config; print(config.check_keys())"`

---

## 🏗️ Architecture

```
CSV File (heart.csv)
      │  pd.DataFrame
      ▼
document_loader.py  ─── clean, impute, binarise target
      │  pd.DataFrame (303 × 12)
      ▼
chunker.py  ─── train/test split, StandardScaler, SMOTE
      │  np.ndarray (X_train, X_test, y_train, y_test) + StandardScaler
      ▼
embedder.py  ─── 6-model CV benchmark, GridSearch, Platt calibration
      │  CalibratedClassifierCV + metrics dict
      ▼
models/  ─── best_model.pkl, scaler.pkl, feature_names.pkl, metrics.json
      │
      │  (app.py loads these via retriever.py)
      ▼
retriever.py  ─── load_artifacts() → (model, scaler, features, metrics)
      │
      ▼
Streamlit UI (app.py)
      │
      ├─ Sidebar form  →  validator.py → ValidationResult
      │                →  chunker.scale_single_patient() → np.ndarray (1, 11)
      │                →  model.predict_proba() → float probability
      │
      ├─ Gauge chart (Plotly)
      ├─ Risk card (Low / Medium / High)
      ├─ SHAP waterfall plot (Matplotlib)
      └─ Download report (.txt)
```

---

## 🧪 Test Suite

| # | Test | What it checks |
|---|------|----------------|
| 1 | Imports | All modules & packages importable |
| 2 | Config | `check_keys()` returns True, constants valid |
| 3 | Chunking | Preprocessing produces correct shapes |
| 4 | Embedding | Training runs, AUC ≥ 0.5, artifacts saved |
| 5 | End-to-End | Load → validate → scale → predict → [0,1] |

---

## 🎯 Features Used

| Feature | Description |
|---------|-------------|
| `age` | Patient age in years |
| `sex` | 0 = Female, 1 = Male |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (0/1) |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved (bpm) |
| `exang` | Exercise-induced angina (0/1) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment (0–2) |

---

## 🔴 Top 5 Errors & Fixes

### 1. `FileNotFoundError: Dataset not found at: data/heart.csv`
**Fix:** Download the Cleveland dataset and place it at `data/heart.csv`.

### 2. `FileNotFoundError: Artifact not found: models/best_model.pkl`
**Fix:** Run `python train_model.py` before `streamlit run app.py`.

### 3. `ModuleNotFoundError: No module named 'xgboost'`
**Fix:** Run `pip install -r requirements.txt` inside your activated venv.

### 4. `ValueError: Dataset is missing required columns`
**Fix:** Ensure your CSV has these columns (lowercase): `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, target`.

### 5. SHAP `TypeError` or empty waterfall
**Fix:** Non-tree models fall back to a bar chart automatically. This is expected for SVM/MLP/KNN.

---

## 📊 Expected Model Performance (Cleveland Dataset)

| Metric | Expected Range |
|--------|---------------|
| ROC-AUC | 0.88 – 0.95 |
| Accuracy | 0.82 – 0.90 |
| F1 Score | 0.82 – 0.90 |
| Brier Score | 0.08 – 0.15 |

---

## ⚠️ Disclaimer

This system is for **educational and research purposes only**. It is not a certified medical device and must not be used for clinical diagnosis without oversight from a qualified healthcare professional.

---

## 📚 References

1. Detrano, R. et al. (1989). *International application of a new probability algorithm for the diagnosis of coronary artery disease.* American Journal of Cardiology.
2. Lundberg, S.M. & Lee, S.I. (2017). *A unified approach to interpreting model predictions.* NeurIPS.
3. Chen, T. & Guestrin, C. (2016). *XGBoost: A scalable tree boosting system.* KDD.
4. Chawla, N.V. et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR.