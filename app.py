import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="VitalScan", page_icon="🩺", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;700;800&display=swap');
html, body, p, label, .stMarkdown { font-family: 'Nunito', sans-serif; }
.stApp { background: linear-gradient(135deg, #FFFFFF 0%, #ECFDF5 50%, #F0FDFA 100%); }
h1 { font-weight: 800 !important; font-size: 3rem !important;
     background: linear-gradient(90deg, #0F766E, #14B8A6, #FB7185);
     -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.sub { color: #0F766E; font-weight: 700; margin-top: -0.6rem; }
.card { background: white; border-radius: 20px; padding: 1.2rem 1.4rem; margin: 0.6rem 0;
        box-shadow: 0 6px 24px rgba(15,118,110,0.15); }
.light { font-size: 2rem; font-weight: 800; }
.stButton>button { background: linear-gradient(90deg, #0F766E, #14B8A6); color: white; border: none;
        border-radius: 14px; padding: 0.6rem 1.6rem; font-weight: 800; }
</style>
""", unsafe_allow_html=True)

st.title("🩺 VitalScan")
st.markdown('<p class="sub">Liver and kidney risk screening from lab values. For learning only, not medical advice.</p>',
            unsafe_allow_html=True)

bundle = joblib.load("vitalscan_models.joblib")
names = {"Liver": "Liver disease", "Kidney": "Kidney disease (CKD)"}
choice = st.selectbox("Choose a screening", list(bundle.keys()), format_func=lambda k: names[k])
info = bundle[choice]

st.subheader("Enter lab values")
st.caption("Starting values are the typical (median) values from real patient data.")
cols = st.columns(2)
values = []
for i, f in enumerate(info["features"]):
    lo, hi, med = info["min"][i], info["max"][i], info["median"][i]
    label = f.replace("_", " ")
    with cols[i % 2]:
        if f == "Gender":
            g = st.selectbox(label, ["Male", "Female"])
            values.append(1.0 if g == "Male" else 0.0)
        else:
            step = 1.0 if (hi - lo) >= 20 else (hi - lo) / 100
            fmt = "%.0f" if step >= 1 else ("%.2f" if step >= 0.01 else "%.3f")
            values.append(st.number_input(label, min_value=float(lo), max_value=float(hi),
                                          value=float(med), step=float(step), format=fmt))

if st.button("Check my risk"):
    row = pd.DataFrame([values], columns=info["features"])
    risk = info["model"].predict_proba(row)[0][1] * 100

    if risk < 30:
        color, label, advice = "#10B981", "GREEN: Low risk", "Values look fine. Keep up regular check-ups."
    elif risk < 60:
        color, label, advice = "#F59E0B", "YELLOW: Moderate risk", "Some values are off. Consider a doctor visit soon."
    else:
        color, label, advice = "#EF4444", "RED: High risk", "Please consult a doctor for proper tests."

    st.markdown('<div class="card"><div class="light" style="color:%s">● %s</div>'
                '<div style="font-size:1.3rem;font-weight:700">Risk score: %.1f%%</div>'
                '<div>%s</div></div>' % (color, label, risk, advice), unsafe_allow_html=True)
    st.progress(int(min(risk, 100)))

    pipe = info["model"]
    sc, lr = pipe.named_steps["scale"], pipe.named_steps["model"]
    contrib = lr.coef_[0] * ((row.values[0] - sc.mean_) / sc.scale_)
    order = [i for i in np.argsort(contrib)[::-1][:3] if contrib[i] > 0.25]

    st.subheader("Top reasons raising the risk")
    reasons = []
    if order:
        for i in order:
            txt = "%s = %.2f (typical: %.2f)" % (info["features"][i].replace("_", " "),
                                                values[i], info["median"][i])
            reasons.append(txt)
            st.markdown('<div class="card">🔸 %s</div>' % txt, unsafe_allow_html=True)
    else:
        st.markdown('<div class="card">No value is pushing the risk up.</div>', unsafe_allow_html=True)

    html = ('<div style="font-family:Arial;border:3px solid %s;border-radius:16px;padding:24px;max-width:480px">'
            '<h2 style="color:#0F766E">VitalScan Summary</h2><p><b>%s</b></p>'
            '<p style="color:%s;font-size:22px"><b>%s - %.1f%%</b></p><p>%s</p><p><b>Top reasons:</b></p><ul>%s</ul>'
            '<p style="font-size:12px;color:gray">For learning only, not medical advice.</p></div>'
            % (color, names[choice], color, label, risk, advice,
               "".join("<li>%s</li>" % r for r in reasons)))
    st.download_button("📄 Download summary card", html, file_name="vitalscan_summary.html", mime="text/html")

st.caption("Trained on real UCI patient data. Made for the CodeAlpha ML Internship.")
