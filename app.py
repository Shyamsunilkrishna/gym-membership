import joblib
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "gym_membership.csv"
MODEL_PATH = BASE_DIR / "membership_model.joblib"

FEATURES = [
    "Age",
    "visit_per_week",
    "avg_time_in_gym",
    "gender",
    "attend_group_lesson",
    "drink_abo",
    "personal_training",
    "uses_sauna",
]
NUMERIC_FEATURES = ["Age", "visit_per_week", "avg_time_in_gym"]
CATEGORICAL_FEATURES = [
    "gender",
    "attend_group_lesson",
    "drink_abo",
    "personal_training",
    "uses_sauna",
]

st.set_page_config(
    page_title="FitForm Analytics",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #090909; color: #ffffff; }
    [data-testid="stSidebar"] { background: #190707; border-right: 2px solid #e11d48; }
    [data-testid="stSidebar"] * { color: #ffffff !important; }
    [data-testid="stHeader"] { background: transparent; }
    h1, h2, h3, h4, h5, h6, p, label, span, .stCaption { color: #ffffff !important; }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color: #ffffff; }
    [data-testid="stContainer"] { border-color: #5e1717 !important; background: #111111; }
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] div[role="combobox"] {
        background: #171717 !important; color: #ffffff !important;
        border-color: #e11d48 !important;
    }
    [data-baseweb="slider"] div { color: #ffffff !important; }
    [data-testid="stNotification"] { background: #1a1010; color: #ffffff; border: 1px solid #e11d48; }
    .metric-card {
        background: #151515; border: 1px solid #e11d48; border-radius: 16px;
        padding: 18px 20px; box-shadow: 0 6px 18px rgba(225, 29, 72, 0.12);
    }
    .metric-card h3 { color: #ffb3bf !important; font-size: 13px; margin: 0 0 8px 0; }
    .metric-card p { color: #ffffff !important; font-size: 28px; font-weight: 750; margin: 0; }
    .prediction-card {
        background: linear-gradient(135deg, #9f1239 0%, #e11d48 100%);
        color: white; border-radius: 18px; padding: 24px;
    }
    .prediction-card h2 { color: white !important; margin-bottom: 6px; }
    .prediction-card p { color: #fff1f3 !important; margin: 0; }
    .stButton > button {
        background: #e11d48; color: white !important; border: 0; border-radius: 10px;
        height: 48px; font-weight: 700;
    }
    .stButton > button:hover { background: #b31336; color: white !important; border: 0; }
    hr { border-color: #3b3b3b; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_or_train_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    df = load_data()
    X = df[FEATURES]
    y = df["abonoment_type"]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        )),
    ])
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    return model


df = load_data()
model = load_or_train_model()

with st.sidebar:
    st.markdown("## FitForm")
    st.caption("MEMBERSHIP INTELLIGENCE")
    st.divider()
    st.markdown("### Prediction workspace")
    st.caption("Estimate the best membership plan from member preferences and activity patterns.")
    st.divider()
    st.markdown("**Dataset**")
    st.write(f"{len(df):,} member records")

st.title("Membership Predictor")
st.caption("Use member activity signals to recommend the right membership type.")

col1, col2, col3, col4 = st.columns(4)
metrics = [
    ("Members", f"{len(df):,}"),
    ("Avg. age", f"{df['Age'].mean():.1f}"),
    ("Avg. visits", f"{df['visit_per_week'].mean():.1f}/wk"),
    ("Premium share", f"{(df['abonoment_type'].eq('Premium').mean() * 100):.0f}%"),
]
for column, (label, value) in zip([col1, col2, col3, col4], metrics):
    with column:
        st.markdown(
            f'<div class="metric-card"><h3>{label}</h3><p>{value}</p></div>',
            unsafe_allow_html=True,
        )

st.write("")
left, right = st.columns([1.12, 0.88], gap="large")

with left:
    st.subheader("Member profile")
    with st.container(border=True):
        profile, activities = st.columns(2)
        with profile:
            age = st.number_input("Age", 12, 100, int(df["Age"].median()))
            gender = st.selectbox("Gender", sorted(df["gender"].dropna().unique()))
            visits = st.slider("Visits per week", 1, 7, int(df["visit_per_week"].median()))
            avg_time = st.slider("Average gym time (minutes)", 10, 300, int(df["avg_time_in_gym"].median()))
        with activities:
            group_lesson = st.toggle("Attends group lessons", value=bool(df["attend_group_lesson"].mode()[0]))
            drink = st.toggle("Drink subscription", value=bool(df["drink_abo"].mode()[0]))
            personal_training = st.toggle("Personal training", value=bool(df["personal_training"].mode()[0]))
            sauna = st.toggle("Uses sauna", value=bool(df["uses_sauna"].mode()[0]))

        predict = st.button("Predict membership", use_container_width=True)

with right:
    st.subheader("Prediction")
    if predict:
        input_data = pd.DataFrame([{
            "Age": age,
            "visit_per_week": visits,
            "avg_time_in_gym": avg_time,
            "gender": gender,
            "attend_group_lesson": group_lesson,
            "drink_abo": drink,
            "personal_training": personal_training,
            "uses_sauna": sauna,
        }])
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        confidence = float(probabilities.max())

        st.markdown(
            f'<div class="prediction-card"><p>Recommended plan</p><h2>{prediction}</h2>'
            f'<p>{confidence:.0%} model confidence</p></div>',
            unsafe_allow_html=True,
        )
        st.write("")

        labels = list(model.classes_)
        fig = go.Figure(go.Bar(
            x=[float(p) * 100 for p in probabilities],
            y=labels,
            orientation="h",
            text=[f"{float(p):.0%}" for p in probabilities],
            textposition="outside",
            marker_color=["#e11d48" if label == prediction else "#5f1f2a" for label in labels],
        ))
        fig.update_layout(
            height=220,
            margin=dict(l=0, r=20, t=10, b=10),
            xaxis=dict(range=[0, 100], title="Probability", ticksuffix="%", tickfont=dict(color="#ffffff"), title_font=dict(color="#ffffff"), gridcolor="#3a3a3a"),
            yaxis=dict(title="", tickfont=dict(color="#ffffff")),
            plot_bgcolor="#111111",
            paper_bgcolor="#090909",
            font=dict(color="#ffffff"),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Complete the member profile, then select **Predict membership**.")

st.divider()

chart1, chart2 = st.columns(2)
with chart1:
    st.subheader("Membership distribution")
    counts = df["abonoment_type"].value_counts().reset_index()
    counts.columns = ["Membership", "Members"]
    fig = go.Figure(go.Bar(
        x=counts["Membership"],
        y=counts["Members"],
        marker_color=["#e11d48", "#6f1d2f", "#2a2a2a"][:len(counts)],
        text=counts["Members"],
        textposition="outside",
    ))
    fig.update_layout(
        height=300,
        margin=dict(l=0, r=0, t=10, b=10),
        plot_bgcolor="#111111",
        paper_bgcolor="#090909",
        font=dict(color="#ffffff"),
        xaxis=dict(tickfont=dict(color="#ffffff"), gridcolor="#3a3a3a"),
        yaxis=dict(tickfont=dict(color="#ffffff"), gridcolor="#3a3a3a"),
    )
    st.plotly_chart(fig, use_container_width=True)

with chart2:
    st.subheader("Activity by membership")
    grouped = df.groupby("abonoment_type", as_index=False)["visit_per_week"].mean()
    fig = go.Figure(go.Bar(
        x=grouped["abonoment_type"],
        y=grouped["visit_per_week"].round(1),
        marker_color="#e11d48",
        text=grouped["visit_per_week"].round(1),
        textposition="outside",
    ))
    fig.update_layout(
        height=300,
        margin=dict(l=0, r=0, t=10, b=10),
        plot_bgcolor="#111111",
        paper_bgcolor="#090909",
        font=dict(color="#ffffff"),
        xaxis=dict(tickfont=dict(color="#ffffff"), gridcolor="#3a3a3a"),
        yaxis=dict(title="Avg. visits/week", tickfont=dict(color="#ffffff"), title_font=dict(color="#ffffff"), gridcolor="#3a3a3a"),
    )
    st.plotly_chart(fig, use_container_width=True)
