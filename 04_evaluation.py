# 04_evaluation.py – compare and interpret the models
# Goal: model comparison, Lasso effects, variable importance, predicted vs. actual


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.inspection import permutation_importance

# --- Section 1: Paths and loading
try:
    START = Path(__file__).resolve().parent
except NameError:                 # no __file__ in interactive console
    START = Path.cwd()
ROOT = next((p for p in [START, *START.parents] if (p / "data").is_dir()), None)
if ROOT is None:
    raise FileNotFoundError(f"Kein Ordner 'data' gefunden (gesucht ab {START})")
OUTPUT, FIGURES, TABELLEN = ROOT / "output", ROOT / "figures", ROOT / "tables"

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

gespeichert = joblib.load(OUTPUT / "modelle.joblib")
modelle = gespeichert["modelle"]
X_test, y_test = gespeichert["X_test"], gespeichert["y_test"]
vergleich = pd.read_csv(TABELLEN / "05_modellvergleich.csv", sep=";")


# --- Section 2: Model comparison plot
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.barplot(data=vergleich, y="Modell", x="Test RMSE (€)", ax=ax[0], color="steelblue")
ax[0].set(title="Fehler auf Testdaten (kleiner = besser)", ylabel="")
sns.barplot(data=vergleich, y="Modell", x="Test R²", ax=ax[1], color="seagreen")
ax[1].set(title="Erklärte Varianz R² (größer = besser)", ylabel="", yticklabels=[])
plt.tight_layout()
plt.savefig(FIGURES / "05_modellvergleich.png")
plt.close()


# --- Section 3: Lasso coefficients
# Target is log(income): coefficient b means about (exp(b) - 1) * 100 % change per unit.
# For degree columns the unit is "this degree instead of Haupt-/Realschule".
lasso_pipe = modelle["Lasso"].regressor_
namen = lasso_pipe.named_steps["vorverarbeitung"].get_feature_names_out()
koef = lasso_pipe.named_steps["modell"].coef_

# Numeric columns were scaled -> convert back to original units (per grade step, per year, ...)
skalierer = (lasso_pipe.named_steps["vorverarbeitung"]
             .named_transformers_["num"].named_steps["skalieren"])
koef = koef.copy()
anzahl_kat = len(namen) - len(skalierer.scale_)
koef[anzahl_kat:] = koef[anzahl_kat:] / skalierer.scale_

lasso_tab = pd.DataFrame({"Variable": namen, "Koeffizient": koef})
lasso_tab["Variable"] = (lasso_tab["Variable"]
                         .str.replace("kat__abschluss_", "Abschluss: ")
                         .str.replace("num__missingindicator_", "fehlt: ")
                         .str.replace("num__", ""))
lasso_tab["Effekt (%)"] = ((np.exp(lasso_tab["Koeffizient"]) - 1) * 100).round(1)
lasso_tab["auf 0 gesetzt"] = lasso_tab["Koeffizient"].abs() < 1e-6
lasso_tab = lasso_tab.round(4)
print("Lasso-Koeffizienten:\n", lasso_tab.to_string(index=False))
print("alpha (gewählt):", round(lasso_pipe.named_steps["modell"].alpha_, 5))
lasso_tab.to_csv(TABELLEN / "06_lasso_koeffizienten.csv", sep=";", index=False)


# --- Section 4: Permutation importance
# Shuffle one column at a time: the bigger the drop in R², the more important the variable
wichtigkeit = []
for name in ["Lineare Regression", "Random Forest", "Gradient Boosting"]:
    pi = permutation_importance(modelle[name], X_test, y_test, n_repeats=10,
                                random_state=42, scoring="r2")
    wichtigkeit.append(pd.DataFrame({"Modell": name, "Variable": X_test.columns,
                                     "R²-Verlust": pi.importances_mean}))
wichtigkeit = pd.concat(wichtigkeit)
wichtigkeit["R²-Verlust"] = wichtigkeit["R²-Verlust"].round(4)
print("\nVariable Importance (R²-Verlust beim Durchmischen):")
print(wichtigkeit.pivot(index="Variable", columns="Modell", values="R²-Verlust")
                 .sort_values("Gradient Boosting", ascending=False))
wichtigkeit.to_csv(TABELLEN / "07_variable_importance.csv", sep=";", index=False)

plt.figure(figsize=(9, 4.5))
reihenfolge = (wichtigkeit.groupby("Variable")["R²-Verlust"].mean()
                          .sort_values(ascending=False).index)
sns.barplot(data=wichtigkeit, y="Variable", x="R²-Verlust", hue="Modell", order=reihenfolge)
plt.title("Variable Importance (Permutation, Testdaten)")
plt.xlabel("Verlust an R², wenn die Variable durchgemischt wird")
plt.ylabel("")
plt.tight_layout()
plt.savefig(FIGURES / "06_variable_importance.png")
plt.close()


# --- Section 5: Predicted vs. actual (best model)
bestes = vergleich.loc[vergleich["Test RMSE (€)"].idxmin(), "Modell"]
print("\nBestes Modell (kleinster Test-RMSE):", bestes)
pred = modelle[bestes].predict(X_test)

# No single points (data privacy): 10 equal-sized groups by prediction, group means
kal = pd.DataFrame({"vorhersage": pred, "wirklich": y_test.values})
kal["gruppe"] = pd.qcut(kal["vorhersage"], 10, labels=False)
kal = kal.groupby("gruppe")[["vorhersage", "wirklich"]].mean()

plt.figure(figsize=(5.5, 5))
plt.plot(kal["vorhersage"], kal["wirklich"], "o-", label=bestes)
grenze = [kal.min().min() * 0.9, kal.max().max() * 1.05]
plt.plot(grenze, grenze, "--", color="gray", label="perfekte Vorhersage")
plt.title("Vorhersage vs. Wirklichkeit (Testdaten, 10 Gruppen)")
plt.xlabel("Mittlere Vorhersage (€)")
plt.ylabel("Mittleres tatsächliches Einkommen (€)")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES / "07_vorhersage_vs_wirklichkeit.png")
plt.close()

print("\nFertig. Neue Abbildungen 05–07 in figures/, Tabellen 06–07 in tables/")
