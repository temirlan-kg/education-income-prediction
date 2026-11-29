# 03_models.py – predictive models for net income
# Goal: compare 5 models via cross-validation and a held-out test set

from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# --- Section 1: Paths
try:
    START = Path(__file__).resolve().parent
except NameError:                 # no __file__ in interactive console
    START = Path.cwd()
ROOT = next((p for p in [START, *START.parents] if (p / "data").is_dir()), None)
if ROOT is None:
    raise FileNotFoundError(f"Kein Ordner 'data' gefunden (gesucht ab {START})")
OUTPUT = ROOT / "output"
TABELLEN = ROOT / "tables"
TABELLEN.mkdir(exist_ok=True)

ZUFALL = 42   # fixed seed for reproducibility


# --- Section 2: Load data, define X and y
df = pd.read_pickle(OUTPUT / "analyse_final.pkl")   # filtered sample from 02

KATEGORISCH = ["abschluss"]
NUMERISCH = ["abschlussnote", "akademiker_eltern",
             "weiblich", "alter_einkommen",
             "jahr_einkommen"]                        # controls for inflation / time

df["weiblich"] = (df["geschlecht"] == 2).astype(int)  # 1 = female, 0 = male

X = df[KATEGORISCH + NUMERISCH]
y = df["einkommen"]                                   # in euros

print("Personen:", len(df))
print("Fehlende Werte in X (%):")
print((X.isna().mean() * 100).round(1))


# --- Section 3: Train/test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=ZUFALL)
print(f"\nTraining: {len(X_train)}  |  Test: {len(X_test)}")


# --- Section 4: Preprocessing
# Degree: one-hot, reference group = Haupt-/Realschule (drop="first")
# Numbers: median imputation + missing indicator (keeps people without a grade, ~52 %),
# then scaling (needed for Lasso)
vorverarbeitung = ColumnTransformer([
    ("kat", OneHotEncoder(drop="first", handle_unknown="ignore"), KATEGORISCH),
    ("num", Pipeline([
        ("fuellen", SimpleImputer(strategy="median", add_indicator=True)),
        ("skalieren", StandardScaler()),
    ]), NUMERISCH),
])


def mit_log(modell):
    """Train on log(income), return predictions in euros."""
    return TransformedTargetRegressor(
        regressor=Pipeline([("vorverarbeitung", vorverarbeitung), ("modell", modell)]),
        func=np.log, inverse_func=np.exp)


# --- Section 5: Models
modelle = {
    # Baseline: predicts the median for everyone, every real model must beat it
    "Baseline (Median)": mit_log(DummyRegressor(strategy="median")),
    "Lineare Regression": mit_log(LinearRegression()),
    # LassoCV picks alpha itself via cross-validation
    "Lasso": mit_log(LassoCV(cv=5, random_state=ZUFALL)),
    "Random Forest": mit_log(RandomForestRegressor(
        n_estimators=300, min_samples_leaf=20, random_state=ZUFALL, n_jobs=-1)),
    "Gradient Boosting": mit_log(GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, random_state=ZUFALL)),
}


# --- Section 6: 5-fold cross-validation (training data) + test evaluation
kfold = KFold(n_splits=5, shuffle=True, random_state=ZUFALL)
ergebnisse = []

for name, modell in modelle.items():
    cv = cross_validate(modell, X_train, y_train, cv=kfold,
                        scoring=["neg_root_mean_squared_error", "r2"])
    cv_rmse = -cv["test_neg_root_mean_squared_error"]
    cv_r2 = cv["test_r2"]

    # Final fit on all training data, evaluate on test set
    modell.fit(X_train, y_train)
    pred = modell.predict(X_test)

    ergebnisse.append({
        "Modell": name,
        "CV RMSE (€)": cv_rmse.mean(),
        "CV RMSE Std": cv_rmse.std(),
        "CV R²": cv_r2.mean(),
        "Test RMSE (€)": np.sqrt(mean_squared_error(y_test, pred)),
        "Test MAE (€)": mean_absolute_error(y_test, pred),
        "Test R²": r2_score(y_test, pred),
    })
    print(f"{name:20s} fertig")

ergebnisse = pd.DataFrame(ergebnisse).round(3)
pd.set_option("display.width", 200)
print("\nModellvergleich:\n", ergebnisse.to_string(index=False))
ergebnisse.to_csv(TABELLEN / "05_modellvergleich.csv", sep=";", index=False)


# --- Section 7: Save for 04_evaluation.py
joblib.dump({"modelle": modelle, "X_test": X_test, "y_test": y_test,
             "X_train": X_train, "y_train": y_train},
            OUTPUT / "modelle.joblib")   # output/ stays local
print("\nGespeichert: output/modelle.joblib, tables/05_modellvergleich.csv")
