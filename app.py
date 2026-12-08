"""Interactive Data Science Salaries 2023 Dashboard & Estimator."""

import pickle

import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import streamlit as st

st.set_page_config(page_title="Data Science Salaries 2023", layout="wide")

EXP_LABELS = {
    "EN": "Entry-Level (EN)",
    "MI": "Mid-Level (MI)",
    "SE": "Senior-Level (SE)",
    "EX": "Executive (EX)",
}


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv("cleaned_salaries.csv")


@st.cache_resource
def load_bundle() -> dict:
    try:
        with open("ds_salary_model.pkl", "rb") as f:
            b = pickle.load(f)
        if b.get("sklearn_version") == sklearn.__version__:
            return b
    except Exception:
        pass

    df_local = pd.read_csv("cleaned_salaries.csv")
    feature_cols = [
        "work_year", "experience_level", "employment_type",
        "job_title", "employee_residence", "remote_ratio",
        "company_location", "company_size",
    ]
    Xtrain, Xtest, ytrain, ytest = train_test_split(df_local[feature_cols], df_local["salary_in_usd"], test_size=0.3, random_state=42)
    num_cols = Xtrain.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = Xtrain.select_dtypes(exclude=["number"]).columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ])
    pipe = Pipeline([("preprocessor", pre), ("model", RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1))])
    pipe.fit(Xtrain, ytrain)
    ypred = pipe.predict(Xtest)
    return {
        "pipeline": pipe,
        "features": feature_cols,
        "mae": round(float(mean_absolute_error(ytest, ypred)), 0),
        "r2": round(float(r2_score(ytest, ypred)), 4),
    }


df = load_data()
bundle = load_bundle()
pipeline = bundle["pipeline"]

with st.sidebar:
    st.title("Data Science Salaries")
    st.write(
        "Compare compensation across job roles, experience levels, remote work, and years, "
        "and estimate USD salary."
    )
    years = st.multiselect("Work Year", options=sorted(df["work_year"].unique()), default=sorted(df["work_year"].unique()))
    exps = st.multiselect(
        "Experience Level",
        options=["EN", "MI", "SE", "EX"],
        default=["EN", "MI", "SE", "EX"],
        format_func=lambda v: EXP_LABELS[v],
    )
    remote_opts = st.multiselect(
        "Remote Work",
        options=[0, 50, 100],
        default=[0, 50, 100],
        format_func=lambda v: {0: "On-Site (0%)", 50: "Hybrid (50%)", 100: "Remote (100%)"}[v],
    )
    st.info(f"Salary Model Test MAE: ${bundle['mae']:,.0f} | R2: {bundle['r2']:.3f}")

filtered = df[
    df["work_year"].isin(years)
    & df["experience_level"].isin(exps)
    & df["remote_ratio"].isin(remote_opts)
]

st.title("Data Science Salaries Interactive Dashboard")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Records", f"{len(filtered):,}")
c2.metric("Median Salary (USD)", f"${filtered['salary_in_usd'].median():,.0f}" if len(filtered) else "$0")
c3.metric("Mean Salary (USD)", f"${filtered['salary_in_usd'].mean():,.0f}" if len(filtered) else "$0")
c4.metric("Unique Job Titles", f"{filtered['job_title'].nunique():,}")

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Top 12 Highest-Paying Roles (Median USD)")
    role_stats = (
        filtered.groupby("job_title", as_index=False)
        .agg(count=("salary_in_usd", "count"), median_usd=("salary_in_usd", "median"))
    )
    top_roles = role_stats[role_stats["count"] >= 10].sort_values("median_usd", ascending=False).head(12)
    if top_roles.empty:
        top_roles = role_stats.sort_values("median_usd", ascending=False).head(12)
    st.bar_chart(top_roles.set_index("job_title")["median_usd"])

with col_b:
    st.subheader("Median Salary by Experience & Remote Work")
    exp_tbl = (
        filtered.groupby("experience_label", as_index=False)
        .agg(count=("salary_in_usd", "count"), median_usd=("salary_in_usd", "median"), mean_usd=("salary_in_usd", "mean"))
        .sort_values("median_usd", ascending=False)
    )
    st.dataframe(exp_tbl, use_container_width=True, hide_index=True)

    rem_tbl = (
        filtered.groupby("remote_label", as_index=False)
        .agg(count=("salary_in_usd", "count"), median_usd=("salary_in_usd", "median"))
        .sort_values("median_usd", ascending=False)
    )
    st.dataframe(rem_tbl, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Estimate Salary (USD)")
with st.container(border=True):
    s1, s2, s3 = st.columns(3)
    with s1:
        job_in = st.selectbox("Job Title", options=sorted(df["job_title"].unique()))
        exp_in = st.selectbox("Experience Level", options=["EN", "MI", "SE", "EX"], index=2, format_func=lambda v: EXP_LABELS[v])
        emp_in = st.selectbox("Employment Type", options=sorted(df["employment_type"].unique()), index=0)
    with s2:
        year_in = st.selectbox("Year", options=sorted(df["work_year"].unique(), reverse=True))
        remote_in = st.selectbox("Remote Ratio", options=[0, 50, 100], index=2, format_func=lambda v: {0: "On-Site (0%)", 50: "Hybrid (50%)", 100: "Remote (100%)"}[v])
        size_in = st.selectbox("Company Size", options=["S", "M", "L"], index=1)
    with s3:
        res_opts = sorted(df["employee_residence"].unique())
        loc_opts = sorted(df["company_location"].unique())
        res_in = st.selectbox("Employee Residence", options=res_opts, index=res_opts.index("US") if "US" in res_opts else 0)
        loc_in = st.selectbox("Company Location", options=loc_opts, index=loc_opts.index("US") if "US" in loc_opts else 0)

if st.button("Predict Salary (USD)", type="primary"):
    sample = pd.DataFrame(
        [
            {
                "work_year": year_in,
                "experience_level": exp_in,
                "employment_type": emp_in,
                "job_title": job_in,
                "employee_residence": res_in,
                "remote_ratio": remote_in,
                "company_location": loc_in,
                "company_size": size_in,
            }
        ],
        columns=bundle["features"],
    )
    est = float(pipeline.predict(sample)[0])
    st.success(f"Estimated Annual Compensation: ${est:,.0f} USD")
