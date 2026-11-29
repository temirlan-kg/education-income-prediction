# 01_data_preparation.py – build the analysis dataset
# Goal: one row per person (ID_t)
# Sources: Basics, Education, spEmp, spSchool

from pathlib import Path
import numpy as np
import pandas as pd
import pyreadstat

# --- Section 1: Paths 
try:
    START = Path(__file__).resolve().parent
except NameError:                                   # no __file__ in interactive console
    START = Path.cwd()

# Project root = first parent folder that contains "data"
ROOT = next((p for p in [START, *START.parents] if (p / "data").is_dir()), None)
if ROOT is None:
    raise FileNotFoundError(f"Kein Ordner 'data' gefunden (gesucht ab {START})")
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
OUTPUT.mkdir(exist_ok=True)


# --- Section 2: Helper functions 
def lade(name, spalten):
    """Load selected columns from a NEPS file."""
    treffer = sorted(DATA.glob(f"*SC6_{name}_D_*.dta"))
    if not treffer:
        raise FileNotFoundError(f"Keine Datei für '{name}' in {DATA} gefunden")
    datei = treffer[0]
    try:
        df, meta = pyreadstat.read_dta(datei, usecols=spalten)
    except UnicodeDecodeError:                      # some files have broken encoding
        df, meta = pyreadstat.read_dta(datei, usecols=spalten, encoding="latin1")
    return df, meta


def missing_zu_nan(df):
    """NEPS convention: negative values are missing codes -> NaN."""
    zahlen = df.select_dtypes("number").columns.drop("ID_t", errors="ignore")
    df[zahlen] = df[zahlen].mask(df[zahlen] < 0)
    return df


# --- Section 3: Basics (one row per person) 
basics_spalten = {
    "ID_t": "id",
    "t700001": "geschlecht",
    "t70000y": "geburtsjahr",
    "tx29000": "alter",
    "tx28102": "bildungsjahre",
    "t731301_g2": "bildung_mutter",   
    "t731351_g2": "bildung_vater",
}
basics, meta_basics = lade("Basics", list(basics_spalten))

# Exception: -5 = "no school degree" is a valid answer, not missing -> recode to 0 first
for spalte in ["t731301_g2", "t731351_g2"]:
    basics[spalte] = basics[spalte].replace(-5, 0)

basics = missing_zu_nan(basics).rename(columns=basics_spalten)

# Academic family: at least one parent with a university degree (CASMIN 7 or 8)
mutter_aka = basics["bildung_mutter"].isin([7, 8])
vater_aka = basics["bildung_vater"].isin([7, 8])
beide_fehlen = basics["bildung_mutter"].isna() & basics["bildung_vater"].isna()
basics["akademiker_eltern"] = (mutter_aka | vater_aka).astype(float)
basics.loc[beide_fehlen, "akademiker_eltern"] = np.nan

print("Basics:", basics.shape)
print("Personen doppelt?", basics["id"].duplicated().any())
print("Akademikerfamilie (1 = ja):")
print(basics["akademiker_eltern"].value_counts(dropna=False))


# --- Section 4: Highest degree (Education)
edu, meta_edu = lade("Education", ["ID_t", "number", "tx28104"])
edu = missing_zu_nan(edu)

# Multiple rows per person -> keep the latest entry
edu = (edu.dropna(subset=["tx28104"])
          .sort_values(["ID_t", "number"])
          .groupby("ID_t", as_index=False)
          .last())
edu = edu.rename(columns={"ID_t": "id", "tx28104": "isced2011"})[["id", "isced2011"]]


def isced_gruppe(code):
    """Group ISCED-2011 codes into readable categories."""
    if pd.isna(code):
        return np.nan
    c = int(code)
    if c <= 254:
        return "1 Haupt-/Realschule oder weniger"
    if 340 <= c <= 344 or 440 <= c <= 444:
        return "2 Abitur ohne Ausbildung"
    if 350 <= c <= 354 or 450 <= c <= 454:
        return "3 Berufsausbildung"
    if 500 <= c <= 560 or c == 650:
        return "4 Meister/Techniker/Fachschule"
    if c in (600, 640, 660):
        return "5 Bachelor"
    if 700 <= c <= 760:
        return "6 Master/Diplom/Staatsexamen"
    if 800 <= c <= 860:
        return "7 Promotion"
    return np.nan


edu["abschluss"] = edu["isced2011"].apply(isced_gruppe)

print("\nPersonen mit Abschluss:", len(edu))
print(edu["abschluss"].value_counts().sort_index())


# --- Section 5: Employment spells (spEmp)
emp_spalten = {
    "ID_t": "id",
    "wave": "welle",
    "spell": "spell",
    "subspell": "subspell",
    "ts23410_g1": "einkommen",      # net income (open answer or imputed from range)
    "ts23410": "einkommen_offen",   # open answer only (robustness check)
    "ts23223_g1": "stunden",        # actual weekly working hours
    "ts23208": "minijob",           # 1 = yes, 2 = no
}
emp, meta_emp = lade("spEmp", list(emp_spalten))
emp = emp.rename(columns=emp_spalten)

# Drop the COVID interim survey (wave = -20)
emp = emp[emp["welle"] > 0]
emp = missing_zu_nan(emp)

print("\nspEmp Zeilen (Episoden x Wellen):", len(emp))


# --- Section 6: Filters 
emp = emp.dropna(subset=["einkommen"])
emp = emp[emp["minijob"] != 1]                  # exclude mini-jobs (missing = keep)
emp = emp[emp["einkommen"] > 0]

print("Zeilen mit gültigem Einkommen (ohne Mini-Job):", len(emp))
print("davon Personen:", emp["id"].nunique())


# --- Section 7: One income per person 
# Latest wave; if several jobs in that wave, the one with most hours (main job)
emp = emp.sort_values(["id", "welle", "stunden"], na_position="first")
eink = emp.drop_duplicates(subset="id", keep="last")
# Note: groupby().last() would mix values from different rows

# Survey year: wave 1 = 2007, then 2007 + wave
eink["jahr_einkommen"] = np.where(eink["welle"] == 1, 2007, 2007 + eink["welle"])

eink = eink[["id", "einkommen", "einkommen_offen", "stunden", "welle", "jahr_einkommen"]]

print("\nEinkommen pro Person:", eink.shape)
print(eink["einkommen"].describe().round(0))


# --- Section 8: Final school grade (spSchool) 
schule_spalten = {
    "ID_t": "id",
    "subspell": "subspell",
    "ts1112y_g1": "endjahr",
    "ts11209": "schulabschluss",
    "ts11218": "abschlussnote",     # overall grade (1.0 to 6.0)
}
schule, meta_schule = lade("spSchool", list(schule_spalten))
schule = schule.rename(columns=schule_spalten)
schule = schule[schule["subspell"] == 0]      # full spells only (subspells are duplicates)
schule = missing_zu_nan(schule)

schule = schule[schule["abschlussnote"].between(0.7, 6.0)]

# Per person: grade of the last school spell (= highest school degree)
schule = schule.sort_values(["id", "endjahr"], na_position="first")
note = schule.drop_duplicates(subset="id", keep="last")[["id", "abschlussnote"]]

print("\nPersonen mit Abschlussnote:", len(note))
print(note["abschlussnote"].describe().round(2))


# --- Section 9: Merge on person ID
df = (basics
      .merge(edu, on="id", how="left")
      .merge(note, on="id", how="left")
      .merge(eink, on="id", how="inner"))   # only persons with income

# Age at time of income report
df["alter_einkommen"] = df["jahr_einkommen"] - df["geburtsjahr"]

# Full-time flag (filtering happens in the analysis)
VOLLZEIT_AB = 35
df["vollzeit"] = df["stunden"] >= VOLLZEIT_AB

print("\nAnalysedatensatz:", df.shape)
print("davon Vollzeit (>= 35 Std.):", df["vollzeit"].sum())
print("\nFehlende Werte pro Spalte (%):")
print((df.isna().mean() * 100).round(1))

# Save (output/ is in .gitignore)
df.to_pickle(OUTPUT / "analyse_datensatz.pkl")
print("\nGespeichert: output/analyse_datensatz.pkl")

df.to_csv(OUTPUT / "analyse_datensatz.csv", index=False, sep=";", encoding="utf-8-sig")
