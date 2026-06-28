"""
dashboard.py
LinkedIn Job Market Analytics Dashboard
Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Job Market Dashboard",
    page_icon="📊",
    layout="wide"
)

# ── DB connection ─────────────────────────────────────────────────────────────
@st.cache_resource
def get_engine():
    password = st.session_state.get("db_password", "")
    return create_engine(
        f"postgresql+psycopg2://postgres:{quote_plus(password)}@localhost:5432/jobmarket"
    )

# Ask for password on first load
if "db_password" not in st.session_state:
    st.title("📊 Job Market Analytics Dashboard")
    pwd = st.text_input("Enter your PostgreSQL password to connect:", type="password")
    if st.button("Connect"):
        st.session_state["db_password"] = pwd
        st.rerun()
    st.stop()

engine = get_engine()

# ── Load data with caching ────────────────────────────────────────────────────
@st.cache_data
def load_data():
    query = """
        SELECT
            title,
            company_name,
            location,
            work_type,
            remote_allowed,
            formatted_experience_level,
            views,
            applies
        FROM postings
        WHERE title IS NOT NULL
    """
    return pd.read_sql(text(query), engine.connect())

@st.cache_data
def top_companies():
    q = """
        SELECT company_name, COUNT(*) as job_count
        FROM postings
        WHERE company_name IS NOT NULL
        GROUP BY company_name
        ORDER BY job_count DESC
        LIMIT 15
    """
    return pd.read_sql(text(q), engine.connect())

@st.cache_data
def work_type_breakdown():
    q = """
        SELECT work_type, COUNT(*) as count
        FROM postings
        WHERE work_type IS NOT NULL
        GROUP BY work_type
        ORDER BY count DESC
    """
    return pd.read_sql(text(q), engine.connect())

@st.cache_data
def experience_breakdown():
    q = """
        SELECT formatted_experience_level as level, COUNT(*) as count
        FROM postings
        WHERE formatted_experience_level IS NOT NULL
        GROUP BY formatted_experience_level
        ORDER BY count DESC
    """
    return pd.read_sql(text(q), engine.connect())

@st.cache_data
def remote_breakdown():
    q = """
        SELECT
            CASE
                WHEN remote_allowed = 1 THEN 'Remote'
                ELSE 'On-site / Hybrid'
            END as remote_status,
            COUNT(*) as count
        FROM postings
        GROUP BY remote_allowed
    """
    return pd.read_sql(text(q), engine.connect())

@st.cache_data
def top_locations():
    q = """
        SELECT location, COUNT(*) as job_count
        FROM postings
        WHERE location IS NOT NULL
        GROUP BY location
        ORDER BY job_count DESC
        LIMIT 15
    """
    return pd.read_sql(text(q), engine.connect())

@st.cache_data
def top_roles():
    q = """
        SELECT title, COUNT(*) as count
        FROM postings
        WHERE title IS NOT NULL
        GROUP BY title
        ORDER BY count DESC
        LIMIT 15
    """
    return pd.read_sql(text(q), engine.connect())

# ── Dashboard UI ──────────────────────────────────────────────────────────────
st.title("📊 LinkedIn Job Market Analytics")
st.caption("Analysing 123,849 job postings | Data source: Kaggle / LinkedIn")

df = load_data()

# ── KPI row ───────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Postings",      f"{len(df):,}")
col2.metric("Unique Companies",    f"{df['company_name'].nunique():,}")
col3.metric("Unique Locations",    f"{df['location'].nunique():,}")
col4.metric("Avg Views per Post",  f"{df['views'].mean():,.0f}")

st.divider()

# ── Row 1: Top companies + Work type ─────────────────────────────────────────
col_a, col_b = st.columns([2, 1])

with col_a:
    st.subheader("🏢 Top Hiring Companies")
    comp_df = top_companies()
    fig = px.bar(
        comp_df, x="job_count", y="company_name",
        orientation="h",
        labels={"job_count": "Job Postings", "company_name": "Company"},
        color="job_count", color_continuous_scale="blues"
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with col_b:
    st.subheader("⏱ Work Type")
    wt_df = work_type_breakdown()
    fig2 = px.pie(wt_df, values="count", names="work_type", hole=0.4)
    fig2.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(fig2, use_container_width=True)

# ── Row 2: Experience level + Remote ─────────────────────────────────────────
col_c, col_d = st.columns(2)

with col_c:
    st.subheader("🎓 Experience Level Required")
    exp_df = experience_breakdown()
    fig3 = px.bar(
        exp_df, x="level", y="count",
        labels={"count": "Postings", "level": "Experience Level"},
        color="count", color_continuous_scale="teal"
    )
    st.plotly_chart(fig3, use_container_width=True)

with col_d:
    st.subheader("🏠 Remote vs On-site")
    rem_df = remote_breakdown()
    fig4 = px.pie(rem_df, values="count", names="remote_status", hole=0.4,
                  color_discrete_sequence=["#636EFA", "#EF553B"])
    fig4.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(fig4, use_container_width=True)

# ── Row 3: Top locations + Top roles ─────────────────────────────────────────
col_e, col_f = st.columns(2)

with col_e:
    st.subheader("📍 Top Locations")
    loc_df = top_locations()
    fig5 = px.bar(
        loc_df, x="job_count", y="location",
        orientation="h",
        labels={"job_count": "Postings", "location": "Location"},
        color="job_count", color_continuous_scale="oranges"
    )
    fig5.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig5, use_container_width=True)

with col_f:
    st.subheader("💼 Most In-Demand Job Titles")
    roles_df = top_roles()
    fig6 = px.bar(
        roles_df, x="count", y="title",
        orientation="h",
        labels={"count": "Postings", "title": "Role"},
        color="count", color_continuous_scale="purples"
    )
    fig6.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig6, use_container_width=True)

# ── Raw data explorer ─────────────────────────────────────────────────────────
st.divider()
st.subheader("🔍 Explore Raw Data")

search = st.text_input("Search job titles", placeholder="e.g. Software Engineer, Data Analyst")
if search:
    filtered = df[df["title"].str.contains(search, case=False, na=False)]
    st.dataframe(filtered[["title", "company_name", "location", "work_type", "formatted_experience_level"]],
                 use_container_width=True)
else:
    st.dataframe(df[["title", "company_name", "location", "work_type", "formatted_experience_level"]].head(50),
                 use_container_width=True)