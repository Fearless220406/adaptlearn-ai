"""Latih Random Forest dan XGBoost untuk klasifikasi tingkat adaptasi siswa."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

TARGET = "Adaptivity Level"
CLASSES = ["Low", "Moderate", "High"]

df = pd.read_csv("data/adaptability.csv", dtype=str)
X = df.drop(columns=TARGET)
y = df[TARGET].map({name: i for i, name in enumerate(CLASSES)})
# Baris dengan fitur yang sama diberi nomor grup yang sama.
groups = X.groupby(list(X.columns)).ngroup()


def build(name):
    if name == "Random Forest":
        model = RandomForestClassifier(n_estimators=200, random_state=42)
    else:
        model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                              random_state=42)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return make_pipeline(encoder, model)


def fit(name, rows):
    pipe = build(name)
    weight = compute_sample_weight("balanced", y.iloc[rows])
    step = pipe.steps[-1][0]
    return pipe.fit(X.iloc[rows], y.iloc[rows], **{f"{step}__sample_weight": weight})


def evaluate(name, splits):
    truth, pred = [], []
    for train, test in splits:
        truth += y.iloc[test].tolist()
        pred += fit(name, train).predict(X.iloc[test]).tolist()
    return {"accuracy": accuracy_score(truth, pred),
            "balanced_accuracy": balanced_accuracy_score(truth, pred),
            "f1_macro": f1_score(truth, pred, average="macro"),
            "confusion": confusion_matrix(truth, pred).tolist()}


grouped = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))
random = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))

results, models = {}, {}
for name in ["Random Forest", "XGBoost"]:
    results[name] = {"Pola baru (utama)": evaluate(name, grouped),
                     "Split acak": evaluate(name, random)}
    models[name] = fit(name, list(range(len(df))))  # model akhir memakai semua data
    for scheme, m in results[name].items():
        print(f"{name} | {scheme}: acc={m['accuracy']:.3f} "
              f"bal={m['balanced_accuracy']:.3f} f1={m['f1_macro']:.3f}")

best = max(results, key=lambda n: results[n]["Pola baru (utama)"]["f1_macro"])
joblib.dump({"models": models, "results": results, "best": best, "classes": CLASSES,
             "options": {c: sorted(X[c].unique()) for c in X.columns},
             "rows": len(df), "unique": int(groups.nunique())}, "model/model.joblib")
print("Model terbaik:", best)
