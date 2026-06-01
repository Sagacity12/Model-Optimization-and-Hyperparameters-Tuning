# 🎓 University Admission Prediction — XGBoost Regressor with Hyperparameter Tuning

A machine learning project that predicts a student's **chance of university admission** based on academic and profile features, using XGBoost with GridSearchCV hyperparameter optimization.

---

## 📁 Project Structure

```
project/
├── Dataset/
│   └── unversity_admission.csv     # Input dataset
├── university_output/              # Output directory for results
└── main.py                         # Main script
```

---

## 📊 Dataset

The dataset contains student profiles with the following features:

| Feature | Description |
|---|---|
| `GRE Score` | Graduate Record Examination score |
| `TOEFL Score` | Test of English as a Foreign Language score |
| `University Rating` | Rating of the undergraduate university (1–5) |
| `SOP` | Statement of Purpose strength (1–5) |
| `LOR` | Letter of Recommendation strength (1–5) |
| `CGPA` | Undergraduate GPA |
| `Research` | Research experience (0 or 1) |
| `Chance of Admit` | Target variable — probability of admission (0–1) |

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.12+
- pip

### Install Dependencies

```bash
pip install numpy pandas seaborn matplotlib plotly xgboost scikit-learn
```

---

## 🚀 How to Run

```bash
python main.py
```

---

## 🔍 Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Displays dataset shape (rows and columns)
- Computes descriptive statistics for `Chance of Admit` (mean, min, max, std)
- Interactive scatter plot: **GRE Score vs Chance of Admit**, colored by University Rating, sized by SOP
- Pairplot for all feature relationships
- Correlation heatmap to identify feature relationships

### 2. Data Preprocessing
- Target variable (`Chance of Admit`) separated from features
- `SOP` column squared to amplify bubble size variation in visualizations
- 80/20 train-test split with `random_state=0`

### 3. Baseline XGBoost Model
Trained with default hyperparameters:

```python
XGBRegressor(
    objective='reg:squarederror',
    learning_rate=0.1,
    max_depth=6,
    n_estimators=100
)
```

### 4. Evaluation Metrics

| Metric | Description |
|---|---|
| **RMSE** | Root Mean Squared Error |
| **MSE** | Mean Squared Error |
| **MAE** | Mean Absolute Error |
| **R²** | Coefficient of Determination |

### 5. Hyperparameter Tuning with GridSearchCV

```python
param_grid = {
    'max_depth':        [3, 6, 10],
    'learning_rate':    [0.01, 0.05, 0.1],
    'n_estimators':     [100, 500, 1000],
    'colsample_bytree': [0.3, 0.7]
}
```

- **Cross-validation:** 5-fold CV
- **Scoring:** `neg_mean_squared_error` (minimizes error)
- Prints best parameters and best estimator after search

---

## 📈 Visualizations

| Chart | Purpose |
|---|---|
| Interactive Scatter (Plotly) | GRE Score vs Admission chance, colored by university rating |
| Pairplot (Seaborn) | Feature-to-feature relationships |
| Heatmap (Seaborn) | Correlation matrix across all features |
| SOP Scatter (modified) | GRE Score vs SOP² bubble chart |

---

## 🧠 Model Variants (Commented Out)

The script also includes commented-out implementations for:

- **RandomizedSearchCV** — faster search over large hyperparameter spaces
- **BayesSearchCV** — efficient search by focusing on promising regions

These can be activated by uncommenting the relevant sections in `main.py`.

---

## 📦 Dependencies

| Library | Version | Purpose |
|---|---|---|
| `numpy` | latest | Numerical computations |
| `pandas` | latest | Data loading and manipulation |
| `seaborn` | latest | Statistical visualizations |
| `matplotlib` | latest | Plot rendering |
| `plotly` | latest | Interactive charts |
| `xgboost` | latest | Gradient boosting model |
| `scikit-learn` | latest | Train/test split, metrics, GridSearchCV |

---

## 📝 Notes

- The `neg_mean_squared_error` scoring in GridSearchCV is intentional — scikit-learn maximizes scores, so negating MSE causes it to minimize error correctly.
- The `SOP` column is squared purely for visualization purposes (more prominent bubble sizes), not as a feature transformation for the model.
- GridSearchCV with the current parameter grid runs **108 fits** (3×3×3×2 combinations × 5 folds) — this may take several minutes.
