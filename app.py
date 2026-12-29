from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AdaptLearn AI", layout="wide")
path = Path(__file__).parent / "model" / "model.joblib"
if not path.exists():
    st.error("Model belum ada. Jalankan dulu: pdm run python train.py")
    st.stop()
b = joblib.load(path)

st.title("AdaptLearn AI")
st.caption("Student Adaptability Level Classification in Online Learning "
           "Using Random Forest and XGBoost")

name = st.radio("Model", list(b["models"]), index=list(b["models"]).index(b["best"]),
                horizontal=True)
with st.form("input"):
    cols = st.columns(3)
    row = {feature: cols[i % 3].selectbox(feature, options)
           for i, (feature, options) in enumerate(b["options"].items())}
    submitted = st.form_submit_button("Prediksi")

if submitted:
    pipe = b["models"][name]
    proba = pipe.predict_proba(pd.DataFrame([row]))[0]
    st.success(f"Tingkat adaptasi: {b['classes'][int(proba.argmax())]}")
    st.bar_chart(pd.DataFrame({"Skor model": proba}, index=b["classes"]))

st.subheader("Evaluasi 5-fold cross-validation")
table = pd.DataFrame([{"Model": m, "Skema": s,
                       **{k: round(v, 3) for k, v in r.items() if k != "confusion"}}
                      for m, schemes in b["results"].items() for s, r in schemes.items()])
st.dataframe(table, hide_index=True)
st.info(f"Data berisi {b['rows']} baris, tetapi hanya {b['unique']} pola fitur unik. "
        "Skema 'Pola baru' menguji pola yang tidak ada di data latih.")

st.subheader(f"Confusion matrix: {name} (pola baru)")
st.dataframe(pd.DataFrame(b["results"][name]["Pola baru (utama)"]["confusion"],
                          index=[f"Asli {c}" for c in b["classes"]],
                          columns=[f"Prediksi {c}" for c in b["classes"]]))

st.subheader(f"Fitur paling berpengaruh: {name}")
st.bar_chart(pd.DataFrame({"Kepentingan": b["models"][name][-1].feature_importances_},
                          index=list(b["options"])))
