import streamlit as st
import pandas as pd
import feedparser
import numpy as np
import re
import os
import matplotlib.pyplot as plt
from datetime import datetime, date
from html.parser import HTMLParser
from transformers import pipeline
from sklearn.linear_model import LinearRegression

DATA_FILE = "job_sentiment.csv"
LAST_RUN_FILE = "last_run_jobs.txt"

RSS_FEEDS = {
    "TechCrunch Jobs":          "https://techcrunch.com/tag/jobs/feed/",
    "Hacker News Jobs":         "https://news.ycombinator.com/jobsrss",
    "Google News":              "https://news.google.com/rss/search?q=ICT+jobs",
    "Google AI":                "https://news.google.com/rss/search?q=AI+hiring",
    "Glassdoor Blog":           "https://www.glassdoor.com/blog/feed/",
    "Reddit Jobs":              "https://www.reddit.com/r/jobs/.rss",
    "Reddit ITCareerQuestions": "https://www.reddit.com/r/ITCareerQuestions/.rss",
    "Reddit Careers":           "https://www.reddit.com/r/careers/.rss",
    "Reddit CScareerquestions": "https://www.reddit.com/r/cscareerquestions/.rss",
}

JOB_KEYWORDS = [
    "job market", "hiring", "recruiting", "employment", "unemployment",
    "layoff", "firing", "downsizing", "restructuring", "job cuts",
    "hiring freeze", "recruitment", "headcount", "workforce",
    "tech jobs", "IT jobs", "software engineer", "developer jobs",
    "programming jobs", "data scientist", "ai jobs", "ml jobs",
    "machine learning jobs", "artificial intelligence jobs",
    "cloud jobs", "devops", "cybersecurity jobs", "network engineer",
    "career", "job search", "interview", "resume", "salary",
    "compensation", "benefits", "remote work", "hybrid work",
    "job growth", "job creation", "job openings", "vacancies",
    "labor market", "employment rate", "wages", "income",
    " AI ", " recruit", " job"
]

ICT_SPECIFIC_KEYWORDS = [
    "software", "programming", "coding", "developer", "engineer",
    "data science", "ai", "artificial intelligence", "machine learning",
    "cloud", "devops", "cybersecurity", "network", "it support",
    "database", "backend", "frontend", "full stack", "mobile",
    "ios", "android", "web development", "ux/ui", "product manager"
]


# ── Models ────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_sentiment_model():
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        tokenizer="cardiffnlp/twitter-roberta-base-sentiment-latest"
    )

@st.cache_resource
def load_emotion_model():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

class HTMLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reset()
        self.fed = []
    def handle_data(self, d):
        self.fed.append(d)
    def get_data(self):
        return " ".join(self.fed)

def clean_text(text: str) -> str:
    stripper = HTMLStripper()
    stripper.feed(text)
    text = stripper.get_data()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def is_about_jobs(text: str) -> bool:
    text = text.lower()
    job_related = any(k in text for k in JOB_KEYWORDS)
    ict_related = any(k in text for k in ICT_SPECIFIC_KEYWORDS)
    if job_related and ict_related:
        return True
    if job_related:
        return sum(1 for k in JOB_KEYWORDS if k in text) >= 2
    return False

def categorize_job_type(text: str) -> str:
    text = text.lower()
    if any(k in text for k in ["ai", "artificial intelligence", "machine learning", "ml"]):
        return "AI/ML"
    if any(k in text for k in ["software", "developer", "programming", "coding"]):
        return "Software Development"
    if any(k in text for k in ["data science", "data analyst", "data engineer"]):
        return "Data Science"
    if any(k in text for k in ["cybersecurity", "security", "infosec"]):
        return "Cybersecurity"
    if any(k in text for k in ["cloud", "devops", "aws", "azure"]):
        return "Cloud/DevOps"
    if any(k in text for k in ["it support", "help desk", "network"]):
        return "IT Support/Networking"
    if any(k in text for k in ["ux", "ui", "design"]):
        return "UX/UI Design"
    return "General ICT"

def emotion_to_sentiment(emotion_scores: list) -> float:
    POSITIVE = {"joy", "surprise"}
    NEGATIVE = {"anger", "disgust", "fear", "sadness"}
    pos = sum(e["score"] for e in emotion_scores if e["label"] in POSITIVE)
    neg = sum(e["score"] for e in emotion_scores if e["label"] in NEGATIVE)
    return round(pos - neg, 4)

def load_last_run():
    if os.path.exists(LAST_RUN_FILE):
        return date.fromisoformat(open(LAST_RUN_FILE).read())
    return None

def save_last_run():
    with open(LAST_RUN_FILE, "w") as f:
        f.write(date.today().isoformat())


# ── Data ──────────────────────────────────────────────────────────────────────

def load_data():
    if os.path.exists(DATA_FILE):
        return pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    return pd.DataFrame(
        columns=["timestamp", "source", "text", "url", "sentiment", "emotion", "job_category", "is_ict"]
    )

def save_data(df):
    df.to_csv(DATA_FILE, index=False)


# ── Fetch ─────────────────────────────────────────────────────────────────────

def fetch_job_articles():
    rows = []
    for source, url in RSS_FEEDS.items():
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:30]:
                title   = entry.get("title", "")
                summary = entry.get("summary", "")
                text    = clean_text(f"{title} {summary}".strip())

                if len(text) < 40 or not is_about_jobs(text):
                    continue

                job_category = categorize_job_type(text)
                rows.append({
                    "timestamp":    datetime.utcnow(),
                    "source":       source,
                    "text":         text,
                    "url":          entry.get("link", ""),
                    "sentiment":    np.nan,
                    "emotion":      None,
                    "job_category": job_category,
                    "is_ict":       job_category != "General ICT"
                })
        except Exception as e:
            print(f"Error fetching {source}: {e}")
    return pd.DataFrame(rows)


# ── Analyse ───────────────────────────────────────────────────────────────────

def analyse(df):
    sent_model = load_sentiment_model()
    emo_model  = load_emotion_model()

    unanalysed = df[df["sentiment"].isna()]
    if unanalysed.empty:
        return df

    for i, row in unanalysed.iterrows():
        try:
            text = row["text"][:512]

            emotions    = emo_model(text)[0]
            top_emotion = max(emotions, key=lambda x: x["score"])["label"]
            df.at[i, "emotion"] = top_emotion

            sent  = sent_model(text)[0]
            label = sent["label"].lower()
            score = sent["score"]

            if label == "positive":
                sentiment_value = score
            elif label == "negative":
                sentiment_value = -score
            else:
                sentiment_value = emotion_to_sentiment(emotions)

            df.at[i, "sentiment"] = sentiment_value

        except Exception as e:
            print(f"Error analyzing article {i}: {e}")
            df.at[i, "sentiment"] = 0.0
            df.at[i, "emotion"]   = "neutral-error"

    return df


# ── Update ────────────────────────────────────────────────────────────────────

def run_update(force=False):
    if not force and load_last_run() == date.today():
        return

    df     = load_data()
    df_new = fetch_job_articles()

    if df_new.empty:
        return

    df_new = analyse(df_new)

    if df.empty:
        df = df_new
    else:
        df = pd.concat([df, df_new], ignore_index=True)
        df = df.drop_duplicates(subset="url", keep="first")

    save_data(df)
    save_last_run()


# ── Trend ─────────────────────────────────────────────────────────────────────

def predict_trend(df, days=7):
    if df.empty:
        return "No data"

    df = df.copy()
    df["date"] = df["timestamp"].dt.date
    daily = df.groupby("date", as_index=False)["sentiment"].mean().tail(days)

    if len(daily) < 3:
        return "Not enough data"

    X     = np.arange(len(daily)).reshape(-1, 1)
    y     = daily["sentiment"].values
    slope = LinearRegression().fit(X, y).coef_[0]

    if slope > 0.01:  return "⬆ Improving"
    if slope < -0.01: return "⬇ Declining"
    return "Stable"


# ── Dashboard ─────────────────────────────────────────────────────────────────

def run_dashboard():
    st.set_page_config("ICT Job Market Sentiment Dashboard", layout="wide")
    st.title("ICT Job Market Sentiment Dashboard")
    st.caption("Tracking sentiment about ICT/AI jobs")
    st.divider()

    st.sidebar.header("Controls")
    if st.sidebar.button("Update Now", type="primary"):
        with st.spinner("Fetching and analyzing job market articles…"):
            run_update(force=True)
            st.rerun()

    show_only_ict = st.sidebar.checkbox("Only ICT specific articles", value=True)
    days_to_show  = st.sidebar.slider("Days to analyze", 7, 90, 14)

    run_update(force=False)
    df = load_data()

    if df.empty:
        st.warning("No articles yet. Click 'Update Now' to fetch articles.")
        return

    if show_only_ict:
        df_display  = df[df["is_ict"] == True].copy()
        filter_note = "(ICT specific)"
    else:
        df_display  = df.copy()
        filter_note = "(All)"

    if df_display.empty:
        st.warning("No ICT specific articles found. Try disabling the filter.")
        return

    cutoff_date = datetime.now() - pd.Timedelta(days=days_to_show)
    df_recent   = df_display[df_display["timestamp"] >= cutoff_date].copy()

    if df_recent.empty:
        st.warning(f"No articles in the last {days_to_show} days. Try increasing the date range.")
        return

    # ── Metrics ───────────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        avg = df_recent["sentiment"].mean()
        st.metric("Avg Sentiment", f"{avg:+.3f}", delta=f"{avg:+.3f}")
    with col2:
        st.metric("Trend", predict_trend(df_recent))
    with col3:
        st.metric("Articles", len(df_recent))
    with col4:
        pct = len(df_recent[df_recent["is_ict"]]) / len(df_recent) * 100
        st.metric("ICT Articles", f"{pct:.1f}%")

    st.divider()

    # ── Row 1: Sentiment chart | Category table | Sources table ───────────────
    df_recent["date"] = df_recent["timestamp"].dt.date
    daily_sentiment   = df_recent.groupby("date")["sentiment"].mean().sort_index()
    today             = pd.Timestamp(datetime.now().date())
    start_date        = today - pd.Timedelta(days=days_to_show - 1)
    full_range        = pd.date_range(start=start_date, end=today, freq="D")
    daily_sentiment   = daily_sentiment.reindex(full_range.date, fill_value=0)

    fig, ax = plt.subplots(figsize=(12, 4), dpi=200)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    colors = ["#4caf50" if v > 0.1 else "#ef5350" if v < -0.1 else "#90a4ae" for v in daily_sentiment]
    ax.bar(full_range, daily_sentiment.values, color=colors)
    ax.axhline(0, color="white", linewidth=0.8, alpha=0.5)
    ax.set_title(f"Daily Average Sentiment (Last {days_to_show} Days)", fontsize=13, color="white")
    ax.set_xlabel("Date", fontsize=11, color="white")
    ax.set_ylabel("Avg Sentiment", fontsize=11, color="white")
    ax.tick_params(axis='x', labelsize=9, colors="white")
    ax.tick_params(axis='y', labelsize=9, colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("white")
        spine.set_alpha(0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()

    col1, col2, col3 = st.columns([4, 1, 1])
    with col1:
        st.subheader(f"Sentiment Trend {filter_note}")
        st.pyplot(fig, transparent=True)
    with col2:
        st.subheader("Job Categories")
        category_counts = df_recent["job_category"].value_counts()
        if not category_counts.empty:
            st.dataframe(category_counts, use_container_width=True)
    with col3:
        st.subheader("Sources")
        source_counts = df_recent["source"].value_counts().head(10)
        if not source_counts.empty:
            st.dataframe(source_counts, use_container_width=True)

    st.divider()

    # ── Row 2: Emotional tone | Sentiment distribution ────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Emotional Tone")
        emotion_counts = df_recent["emotion"].value_counts()
        if not emotion_counts.empty:
            st.bar_chart(emotion_counts, height=273)
        else:
            st.info("No emotion data yet.")
    with col2:
        st.subheader("Sentiment Distribution")
        bins = pd.cut(
            df_recent["sentiment"],
            bins=[-1, -0.3, -0.1, 0.1, 0.3, 1],
            labels=["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]
        )
        st.bar_chart(bins.value_counts().sort_index(), height=300)

    st.divider()

    # ── Row 3: Recent articles ────────────────────────────────────────────────
    st.subheader(f"Recent Articles {filter_note}")
    table = df_recent.sort_values("timestamp", ascending=False).head(50).copy()
    table["Date"]      = table["timestamp"].dt.date
    table["Title"]     = table["text"].str.slice(0, 80) + "…"
    table["Emotion"]   = table["emotion"]
    table["Sentiment"] = table["sentiment"]
    table["Category"]  = table["job_category"]
    table["Link"]      = table["url"]

    def color_sentiment(val):
        try:
            val = float(val)
            if val > 0.2:  return "color: #4caf50; font-weight: bold;"
            if val < -0.2: return "color: #ef5350; font-weight: bold;"
            return "color: #ffca28;"
        except (TypeError, ValueError):
            return ""

    st.dataframe(
        table[["Date", "Title", "Category", "Sentiment", "Emotion", "Link"]]
            .style.map(color_sentiment, subset=["Sentiment"]),
        hide_index=True,
        use_container_width=True,
        column_config={
            "Link": st.column_config.LinkColumn(label="Open", display_text="🔗 Read")
        }
    )

    st.sidebar.header("Export")
    st.sidebar.download_button(
        label="Download Data",
        data=df_recent.to_csv(index=False).encode("utf-8"),
        file_name=f"job_sentiment_{date.today()}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    run_dashboard()