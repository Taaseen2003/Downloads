from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "heart_cleaned.csv"
MODEL = ROOT / "models" / "heart_disease_model.joblib"
METRICS = ROOT / "reports" / "model_comparison.csv"
SUMMARY = ROOT / "reports" / "training_summary.json"
VIZ = ROOT / "visualizations"
HERO = ROOT / "assets" / "heart_hero.png"
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

st.set_page_config(page_title="CardioLens | Heart Analytics", page_icon="🫀", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--navy:#10243a;--navy2:#173d58;--teal:#13b8aa;--cyan:#62d9e5;--ink:#172b43;--muted:#718198;--line:#e5edf4;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;}
.stApp{background:linear-gradient(180deg,#f4f8fc 0%,#edf3f8 100%);}
.block-container{max-width:1480px;padding-top:1.4rem;padding-bottom:3rem;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d2035,#143b53);border-right:1px solid #24445c;}
[data-testid="stSidebar"] *{color:#eaf4fa;}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:7px 10px;border-radius:10px;}
[data-testid="stSidebar"] hr{border-color:#31536a;}
h1,h2,h3{font-family:'Manrope',sans-serif;color:var(--ink);letter-spacing:-.035em;}
h1{font-weight:800!important;} h2{font-weight:800!important;} h3{font-weight:750!important;}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:17px;padding:16px 18px;box-shadow:0 7px 22px rgba(20,48,75,.045);}
[data-testid="stMetricLabel"] p{color:#708198;font-weight:600;}
[data-testid="stMetricValue"]{color:#152d46;font-family:'Manrope',sans-serif;font-weight:800;}
.stButton>button,.stDownloadButton>button{border:0;border-radius:11px;background:linear-gradient(110deg,#0e9d98,#167a9a);color:#fff;font-weight:700;padding:.62rem 1rem;}
.stButton>button:hover,.stDownloadButton>button:hover{color:#fff;border:0;filter:brightness(1.08);}
div[data-testid="stTabs"] button{font-weight:700;}
.hero-wrap{background:linear-gradient(112deg,#10243a 0%,#16425d 60%,#087e83 100%);border-radius:24px;padding:27px 30px;color:#fff;box-shadow:0 16px 38px rgba(16,36,58,.17);margin-bottom:18px;}
.hero-kicker{color:#76e3d8;text-transform:uppercase;letter-spacing:.16em;font-size:.72rem;font-weight:800;margin-bottom:10px;}
.hero-title{font-family:'Manrope',sans-serif;color:#fff;font-size:2.25rem;line-height:1.12;font-weight:800;margin:0 0 10px 0;}
.hero-copy{color:#d4e7f1;font-size:1rem;line-height:1.6;margin:0;max-width:680px;}
.pill{display:inline-block;border:1px solid rgba(119,226,216,.35);background:rgba(19,184,170,.12);color:#a8f2e9;padding:5px 10px;border-radius:99px;font-size:.72rem;font-weight:700;margin-top:16px;}
.section-kicker{color:#0b9c96;text-transform:uppercase;letter-spacing:.14em;font-size:.7rem;font-weight:800;margin-bottom:4px;}
.surface{background:#fff;border:1px solid var(--line);border-radius:18px;padding:18px 20px;box-shadow:0 6px 22px rgba(20,48,75,.035);margin-bottom:12px;}
.muted{color:#7d8da2;font-size:.84rem;}
.step{display:flex;gap:12px;align-items:flex-start;padding:12px 0;border-bottom:1px solid #edf1f5;}
.step:last-child{border-bottom:0;}
.step-num{min-width:30px;height:30px;border-radius:10px;background:#e7f8f6;color:#078e88;font-weight:800;display:flex;align-items:center;justify-content:center;}
.result-good{background:#e9f8f4;border:1px solid #c5ebe2;border-radius:17px;padding:18px;}
.result-watch{background:#fff3ef;border:1px solid #f7d6ce;border-radius:17px;padding:18px;}
div[data-testid="stAlert"]{border-radius:13px;}
footer{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# Sidebar identity and navigation
with st.sidebar:
    st.markdown("<div style='font-family:Manrope;font-size:1.55rem;font-weight:800;color:#fff'>◈ CardioLens</div>", unsafe_allow_html=True)
    st.caption("HEART HEALTH · MACHINE LEARNING LAB")
    st.markdown("---")
    page = st.radio("WORKSPACE", ["Overview", "Data explorer", "Visual gallery", "Model lab", "Prediction studio", "Project details"], label_visibility="visible")
    st.markdown("---")
    st.markdown("**PROJECT STATUS**")
    st.markdown("<span style='color:#8ce7d9'>●</span> Dataset workspace", unsafe_allow_html=True)
    st.markdown("<span style='color:#8ce7d9'>●</span> Model pipeline", unsafe_allow_html=True)
    st.markdown("<span style='color:#8ce7d9'>●</span> Interactive dashboard", unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Academic machine-learning project · Educational use only")

if not DATA.exists():
    st.error("Cleaned dataset is missing. Run `python 04_run_all_steps.py` from the project folder first.")
    st.stop()

df = pd.read_csv(DATA)
df.columns = df.columns.str.strip().str.lower()
missing_cols = sorted(set(FEATURES + ["target"]) - set(df.columns))
if missing_cols:
    st.error("Dataset is missing required columns: " + ", ".join(missing_cols))
    st.stop()

# Hero banner shared across pages
if page == "Overview":
    left, right = st.columns([1.12, .88], gap="large")
    with left:
        st.markdown("""
        <div class="hero-wrap">
          <div class="hero-kicker">CARDIOLENS · INTELLIGENCE WORKSPACE</div>
          <div class="hero-title">A clearer view of<br>heart health data.</div>
          <p class="hero-copy">An end-to-end machine-learning project to explore clinical data, compare predictive models and demonstrate an interactive prediction workflow.</p>
          <span class="pill">DATA SCIENCE · CLASSIFICATION · VISUAL ANALYTICS</span>
        </div>""", unsafe_allow_html=True)
    with right:
        if HERO.exists():
            st.image(str(HERO), use_container_width=True)
        else:
            st.markdown("<div class='hero-wrap'><h2 style='color:white'>CardioLens</h2><p class='hero-copy'>Heart health analytics workspace</p></div>", unsafe_allow_html=True)
else:
    st.markdown(f"<div class='section-kicker'>CARDIOLENS / WORKSPACE</div><h1 style='margin-top:0'>{page}</h1>", unsafe_allow_html=True)
    st.markdown("<div class='muted'>Explore the project outputs, model evaluation and interactive tools.</div>", unsafe_allow_html=True)

st.warning("Educational demonstration only — this is not a medical device. Predictions are not diagnoses or clinical risk estimates and must not guide treatment or care decisions.")

# Overview
if page == "Overview":
    st.markdown("<div class='section-kicker'>PROJECT SNAPSHOT</div>", unsafe_allow_html=True)
    st.subheader("The project at a glance")
    a,b,c,d = st.columns(4)
    a.metric("Dataset records", f"{len(df):,}")
    b.metric("Input features", f"{len(FEATURES)}")
    c.metric("Missing values", f"{int(df[FEATURES + ['target']].isna().sum().sum()):,}")
    d.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    st.markdown("### From raw data to model output")
    c1,c2,c3,c4 = st.columns(4)
    for col, n, title, desc in [
        (c1,"01","Prepare data","Clean, validate and structure the dataset."),
        (c2,"02","Explore patterns","Review distributions and relationships."),
        (c3,"03","Train models","Compare three classification algorithms."),
        (c4,"04","Test predictions","Explore a sample model output interactively.")]:
        with col:
            st.markdown(f"<div class='surface'><div class='section-kicker'>STEP {n}</div><h3>{title}</h3><div class='muted'>{desc}</div></div>", unsafe_allow_html=True)
    l,r = st.columns([1,1], gap="large")
    with l:
        st.markdown("<div class='surface'><h3>Target class distribution</h3><div class='muted'>Original target labels from the supplied dataset</div>", unsafe_allow_html=True)
        counts = df["target"].value_counts().sort_index().rename(index={0:"Class 0",1:"Class 1"}).rename_axis("Dataset label").reset_index(name="Records")
        fig = px.pie(counts, names="Dataset label", values="Records", hole=.66, color="Dataset label", color_discrete_map={"Class 0":"#4779c7","Class 1":"#13a99e"})
        fig.update_traces(textinfo="label+percent", textposition="outside", marker=dict(line=dict(color="white",width=3)))
        fig.update_layout(height=330, margin=dict(l=8,r=8,t=10,b=10), showlegend=False, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with r:
        st.markdown("<div class='surface'><h3>Project workflow</h3><div class='muted'>A transparent, reproducible ML pipeline</div>", unsafe_allow_html=True)
        for n,t,dsc in [("01","Data preparation","Handle missing values, duplicates and schema checks."),("02","Exploratory analysis","Generate individual plots for key dataset features."),("03","Model evaluation","Train Logistic Regression, Random Forest and SVM."),("04","Interactive demo","Submit example values and inspect model output.")]:
            st.markdown(f"<div class='step'><div class='step-num'>{n}</div><div><b>{t}</b><div class='muted'>{dsc}</div></div></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    if METRICS.exists():
        metrics = pd.read_csv(METRICS)
        best = metrics.iloc[0]
        st.markdown("### Current saved model evaluation")
        m1,m2,m3 = st.columns(3)
        m1.metric("Selected model", str(best["Model"]))
        m2.metric("Test accuracy", f"{best['Accuracy']:.1%}")
        m3.metric("Test recall", f"{best['Recall']:.1%}")
        st.caption("Metrics are from the saved stratified hold-out test split, not a clinical validation study.")

elif page == "Data explorer":
    st.markdown("<div class='section-kicker'>STEP 01 · UNDERSTAND YOUR DATA</div>", unsafe_allow_html=True)
    st.subheader("Dataset quality and structure")
    a,b,c,d = st.columns(4)
    a.metric("Rows", f"{len(df):,}"); b.metric("Columns", f"{df.shape[1]}"); c.metric("Missing cells", int(df.isna().sum().sum())); d.metric("Duplicate rows", int(df.duplicated().sum()))
    tab1,tab2,tab3 = st.tabs(["Dataset preview", "Descriptive statistics", "Data quality"])
    with tab1:
        st.dataframe(df.head(30), use_container_width=True, hide_index=True)
        st.download_button("Download cleaned dataset", df.to_csv(index=False).encode("utf-8"), "heart_cleaned.csv", "text/csv")
    with tab2:
        st.dataframe(df.describe().T, use_container_width=True)
    with tab3:
        quality = pd.DataFrame({"Data type":df.dtypes.astype(str),"Missing values":df.isna().sum(),"Missing %":(df.isna().mean()*100).round(2),"Unique values":df.nunique()})
        st.dataframe(quality, use_container_width=True)
        st.plotly_chart(px.bar(quality.reset_index(), x="index", y="Missing values", title="Missing values by field", color_discrete_sequence=["#13a99e"]), use_container_width=True)

elif page == "Visual gallery":
    st.markdown("<div class='section-kicker'>STEP 02 · EXPLORATORY DATA ANALYSIS</div>", unsafe_allow_html=True)
    st.subheader("A gallery of individual graphical representations")
    st.caption("Each chart is saved as its own PNG file in the visualizations folder.")
    chart_files = sorted(VIZ.glob("*.png"))
    if not chart_files:
        st.info("No chart images found. Run `python 04_run_all_steps.py` first.")
    else:
        options = {f.stem.replace("_"," ").title(): f for f in chart_files}
        selected = st.selectbox("Choose a chart", list(options.keys()))
        file = options[selected]
        st.image(str(file), caption=selected, use_container_width=True)
        st.download_button("Download this chart (PNG)", file.read_bytes(), file_name=file.name, mime="image/png")
        st.markdown("### All charts")
        for start in range(0, len(chart_files), 2):
            cols = st.columns(2)
            for col, chart_file in zip(cols, chart_files[start:start+2]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{chart_file.stem.replace('_',' ').title()}**")
                        st.image(str(chart_file), use_container_width=True)
                        st.download_button("Download PNG", chart_file.read_bytes(), file_name=chart_file.name, mime="image/png", key=f"gallery_{chart_file.name}")

elif page == "Model lab":
    st.markdown("<div class='section-kicker'>STEP 03 · TRAIN AND EVALUATE</div>", unsafe_allow_html=True)
    st.subheader("Compare machine-learning algorithms")
    if not METRICS.exists():
        st.info("Model results are not available. Run `python 04_run_all_steps.py` from the project folder.")
    else:
        metrics = pd.read_csv(METRICS)
        metric_cols = ["Accuracy","Precision","Recall","F1","ROC-AUC"]
        if SUMMARY.exists():
            summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
            st.success(f"Selected model: {summary.get('selected_model', metrics.iloc[0]['Model'])} · Selection rule: highest recall, then ROC-AUC.")
        best = metrics.iloc[0]
        k = st.columns(5)
        for col, metric in zip(k, metric_cols): col.metric(metric, f"{best[metric]:.1%}")
        tab1,tab2,tab3 = st.tabs(["Model comparison", "Confusion matrix", "Metric explanations"])
        with tab1:
            fig = px.bar(metrics.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score"), x="Model", y="Score", color="Metric", barmode="group", text_auto=".0%", title="Held-out test-set performance")
            fig.update_yaxes(range=[0,1], tickformat=".0%")
            fig.update_layout(height=430, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(metrics.style.format({m:"{:.1%}" for m in metric_cols}), use_container_width=True, hide_index=True)
            st.download_button("Download model metrics CSV", metrics.to_csv(index=False).encode(), "model_comparison.csv", "text/csv")
        with tab2:
            cm_file = ROOT / "reports" / "confusion_matrix.csv"
            if cm_file.exists():
                cm = pd.read_csv(cm_file, index_col=0)
                fig = px.imshow(cm, text_auto=True, aspect="auto", color_continuous_scale="Teal", labels=dict(x="Predicted label", y="Actual label", color="Records"), title="Confusion matrix · selected model")
                fig.update_layout(height=390)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(cm, use_container_width=True)
            else:
                st.info("Confusion matrix file is not available.")
        with tab3:
            st.markdown("- **Accuracy:** share of all test records classified correctly.\n- **Precision:** share of positive predictions that were correct.\n- **Recall:** share of actual positive-label records identified by the model.\n- **F1:** harmonic mean of precision and recall.\n- **ROC-AUC:** ability to rank positive-label records above negative-label records across thresholds.")
            st.caption("These definitions describe classification metrics, not medical performance or clinical usefulness.")

elif page == "Prediction studio":
    st.markdown("<div class='section-kicker'>STEP 04 · INTERACTIVE DEMONSTRATION</div>", unsafe_allow_html=True)
    st.subheader("Prediction studio")
    l,r = st.columns([1.1,.9], gap="large")
    with l:
        st.markdown("<div class='surface'><h3>Enter sample feature values</h3><div class='muted'>Use the controls to create a sample row matching the dataset's 13 input features.</div>", unsafe_allow_html=True)
        if not MODEL.exists():
            st.info("Trained model not found. Run `python 04_run_all_steps.py` first.")
        else:
            model = joblib.load(MODEL)
            with st.form("cardio_prediction"):
                st.markdown("**Personal and symptom features**")
                x1,x2,x3 = st.columns(3)
                with x1: age = st.number_input("Age (years)", 18, 100, 50)
                with x2: sex = st.selectbox("Sex", ["Male","Female"])
                with x3: cp = st.selectbox("Chest pain type", [0,1,2,3], help="Dataset-coded category")
                st.markdown("**Clinical measurements**")
                x1,x2,x3 = st.columns(3)
                with x1: bp = st.number_input("Resting blood pressure", 70, 250, 120)
                with x2: chol = st.number_input("Cholesterol (mg/dl)", 80, 700, 240)
                with x3: hr = st.number_input("Maximum heart rate", 50, 250, 150)
                st.markdown("**Additional test features**")
                x1,x2,x3 = st.columns(3)
                with x1:
                    fbs = st.selectbox("Fasting blood sugar >120", ["No","Yes"])
                    restecg = st.selectbox("Resting ECG", [0,1,2])
                with x2:
                    exang = st.selectbox("Exercise-induced angina", ["No","Yes"])
                    oldpeak = st.number_input("ST depression", 0.0, 10.0, 1.0, .1)
                with x3:
                    slope = st.selectbox("Peak exercise ST slope", [0,1,2])
                    ca = st.selectbox("Major vessels", [0,1,2,3,4])
                    thal = st.selectbox("Thal category", [0,1,2,3])
                submitted = st.form_submit_button("Run sample prediction", type="primary", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
    with r:
        if HERO.exists(): st.image(str(HERO), use_container_width=True)
        st.markdown("<div class='surface'><h3>How to read the result</h3><p class='muted'>The model returns one of the dataset's two target labels and a probability score for class 1. The target label's medical interpretation depends on the original dataset definition.</p></div>", unsafe_allow_html=True)
    if MODEL.exists() and 'submitted' in locals() and submitted:
        sample = pd.DataFrame([{"age":age,"sex":1 if sex=="Male" else 0,"cp":cp,"trestbps":bp,"chol":chol,"fbs":int(fbs=="Yes"),"restecg":restecg,"thalach":hr,"exang":int(exang=="Yes"),"oldpeak":oldpeak,"slope":slope,"ca":ca,"thal":thal}], columns=FEATURES)
        prediction = int(model.predict(sample)[0])
        probability = float(model.predict_proba(sample)[0,1])
        st.markdown("### Model output")
        c1,c2 = st.columns([.8,1.2])
        with c1:
            st.metric("Predicted dataset label", f"Class {prediction}")
            st.metric("Model probability for class 1", f"{probability:.1%}")
        with c2:
            chart = pd.DataFrame({"Dataset class":["Class 0","Class 1"],"Model probability":[1-probability,probability]})
            fig = px.bar(chart, x="Dataset class", y="Model probability", color="Dataset class", text_auto=".1%", range_y=[0,1], color_discrete_map={"Class 0":"#4779c7","Class 1":"#13a99e"}, title="Model output probability")
            st.plotly_chart(fig, use_container_width=True)
        with st.expander("Review sample inputs"):
            st.dataframe(sample, use_container_width=True, hide_index=True)
        st.caption("This is a model demonstration only. It is not an individual's clinical probability or medical risk estimate.")

elif page == "Project details":
    st.markdown("<div class='section-kicker'>PROJECT DOCUMENTATION</div>", unsafe_allow_html=True)
    st.subheader("Inside the CardioLens project")
    st.markdown("""
    <div class='surface'>
      <h3>Technology stack</h3>
      <p>Python · Pandas · NumPy · Scikit-learn · Plotly · Matplotlib · Streamlit · Joblib</p>
      <h3>Machine-learning workflow</h3>
      <p>Data cleaning → Exploratory data analysis → Feature preprocessing → Train/test split → Model training → Evaluation → Interactive demonstration</p>
      <h3>Models compared</h3>
      <p>Logistic Regression · Random Forest Classifier · Support Vector Machine</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("### Project files")
    for folder in ["data","models","reports","visualizations","assets"]:
        files = sorted((ROOT/folder).glob("*")) if (ROOT/folder).exists() else []
        with st.expander(f"{folder}/ · {len(files)} files"):
            for file in files:
                if file.is_file(): st.write(f"📄 {file.name} · {file.stat().st_size:,} bytes")
    st.info("The supplied heart-disease dataset and its target coding are retained for this educational project. Evaluation metrics are specific to the selected train/test split and are not externally validated clinical evidence.")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#8392a5;font-size:.78rem'>CARDIOLENS · HEART DISEASE MACHINE-LEARNING PROJECT · EDUCATIONAL USE ONLY</div>", unsafe_allow_html=True)
