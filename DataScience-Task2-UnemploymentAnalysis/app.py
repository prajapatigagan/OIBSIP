from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="India Unemployment Dashboard", page_icon="📉", layout="wide")
sns.set_theme(style="whitegrid")

LOCKDOWN = pd.Timestamp("2020-03-25")  # start of India's national COVID-19 lockdown
NUM_COLS = ["Unemployment_Rate", "Employed", "Labour_Participation_Rate"]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Same cleaning steps as the notebook."""
    df = raw.copy()
    df.columns = df.columns.str.strip()
    df = df.dropna(how="all").drop_duplicates().reset_index(drop=True)

    rename = {}
    for c in df.columns:
        low = c.lower()
        if "unemployment rate" in low:
            rename[c] = "Unemployment_Rate"
        elif "employed" in low:
            rename[c] = "Employed"
        elif "participation" in low:
            rename[c] = "Labour_Participation_Rate"
        elif c == "Region.1":
            rename[c] = "Zone"
    df = df.rename(columns=rename)

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    try:
        df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    except ValueError:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@st.cache_data
def load_data(source) -> pd.DataFrame:
    return clean(pd.read_csv(source))


# ---------------- Load data ----------------
st.title("📉 India Unemployment Dashboard")
st.caption("Oasis Infobyte Internship | Regional and COVID-19 impact analysis")

folder = Path(__file__).parent
csv_files = [p for p in folder.glob("*.csv") if "unemploy" in p.name.lower()]

if csv_files:
    df = load_data(csv_files[0])
else:
    uploaded = st.file_uploader("Upload the 'Unemployment in India' CSV file", type="csv")
    if uploaded is None:
        st.info("CSV not found in this folder. Upload it above to see the dashboard.")
        st.stop()
    df = load_data(uploaded)

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")
all_regions = sorted(df["Region"].unique())
default_states = [s for s in ["Delhi", "Maharashtra", "Tamil Nadu", "Uttar Pradesh", "Kerala"] if s in all_regions]
if len(default_states) < 3:
    default_states = all_regions[:3]

selected = st.sidebar.multiselect("States for trend chart", all_regions, default=default_states)

dmin, dmax = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    start, end = pd.Timestamp(dmin), pd.Timestamp(dmax)

view = df[(df["Date"] >= start) & (df["Date"] <= end)]
if view.empty:
    st.warning("No data in the selected date range.")
    st.stop()

# ---------------- KPI cards ----------------
region_avg = view.groupby("Region")["Unemployment_Rate"].mean().sort_values(ascending=False)
monthly = view.groupby(view["Date"].dt.to_period("M"))["Unemployment_Rate"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("States / regions", view["Region"].nunique())
c2.metric("Average unemployment", f"{view['Unemployment_Rate'].mean():.2f}%")
c3.metric("Highest state (avg)", region_avg.index[0], f"{region_avg.iloc[0]:.1f}%")
c4.metric("Peak month", monthly.idxmax().strftime("%b %Y"), f"{monthly.max():.1f}%")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Trend", "Top 10 States", "Correlation", "Pre vs Post COVID", "Data"]
)

# ---------------- Tab 1: trend ----------------
with tab1:
    st.subheader("Unemployment rate over time")
    fig, ax = plt.subplots(figsize=(11, 5))
    avg = view.groupby("Date")["Unemployment_Rate"].mean()
    ax.plot(avg.index, avg.values, color="black", linewidth=2.5, linestyle=":", label="All-state average")
    # each state has Rural and Urban rows, so average them per state and month first
    state_month = view.groupby(["Region", "Date"])["Unemployment_Rate"].mean().reset_index()
    for s in selected:
        sub = state_month[state_month["Region"] == s].sort_values("Date")
        ax.plot(sub["Date"], sub["Unemployment_Rate"], marker="o", label=s)
    if start < LOCKDOWN < end:
        ax.axvline(LOCKDOWN, color="red", linestyle="--", label="Lockdown (25 Mar 2020)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Unemployment rate (%)")
    ax.legend(ncol=2)
    plt.xticks(rotation=45)
    st.pyplot(fig)
    st.caption("A sharp rise after the dashed red line shows the immediate effect of the lockdown.")

# ---------------- Tab 2: top 10 ----------------
with tab2:
    st.subheader("Top 10 states by average unemployment rate")
    top10 = region_avg.head(10).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top10.index, top10.values, color=sns.color_palette("rocket_r", len(top10)))
    for i, v in enumerate(top10.values):
        ax.text(v + 0.2, i, f"{v:.1f}%", va="center")
    ax.set_xlabel("Average unemployment rate (%)")
    st.pyplot(fig)

# ---------------- Tab 3: correlation ----------------
with tab3:
    st.subheader("Correlation heatmap")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(view[NUM_COLS].corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f", ax=ax)
    st.pyplot(fig)
    st.caption("Values near +1 or -1 mean a strong relationship; near 0 means almost none.")

# ---------------- Tab 4: pre vs post ----------------
with tab4:
    st.subheader("Pre-COVID vs Post-COVID (split at 25 March 2020)")
    period = np.where(df["Date"] < LOCKDOWN, "Pre-COVID", "Post-COVID")
    full = df.assign(Period=period)
    if full["Period"].nunique() < 2:
        st.warning("The dataset needs rows both before and after 25 March 2020 for this comparison.")
    else:
        avg_p = full.groupby("Period")[NUM_COLS].mean().loc[["Pre-COVID", "Post-COVID"]]
        pre, post = avg_p.loc["Pre-COVID", "Unemployment_Rate"], avg_p.loc["Post-COVID", "Unemployment_Rate"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Pre-COVID average", f"{pre:.2f}%")
        m2.metric("Post-COVID average", f"{post:.2f}%")
        m3.metric("Change", f"{post - pre:+.2f} pts")

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, col, t in zip(axes, NUM_COLS, ["Unemployment Rate (%)", "Employed", "Labour Participation (%)"]):
            sns.barplot(x=avg_p.index, y=avg_p[col], hue=avg_p.index, palette=["#4c9be8", "#e8504c"], legend=False, ax=ax)
            ax.set_title(t)
            ax.set_xlabel("")
            ax.set_ylabel("")
        plt.tight_layout()
        st.pyplot(fig)

        sp = full.pivot_table(index="Region", columns="Period", values="Unemployment_Rate", aggfunc="mean")
        sp["Change"] = (sp["Post-COVID"] - sp["Pre-COVID"]).round(2)
        st.write("**States with the biggest increase (percentage points):**")
        st.dataframe(sp.round(2).sort_values("Change", ascending=False).head(10))

# ---------------- Tab 5: data ----------------
with tab5:
    st.subheader("Cleaned data")
    st.dataframe(view.drop(columns=["Frequency"], errors="ignore"), hide_index=True)
    st.download_button("Download filtered data (CSV)", view.to_csv(index=False), "unemployment_filtered.csv")