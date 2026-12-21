import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Brand Sentiment Dashboard", page_icon="📊", layout="wide")


colors = {"positive": "#2ecc71", "neutral": "#f5b942", "negative": "#ff5c5c"}
main_color = "#7C5CFF"


st.html("""<style>
.stApp {background: linear-gradient(160deg, #0E1117 0%, #141a2e 100%);}
section[data-testid="stSidebar"] {background: #141a2b;}
footer {visibility: hidden;}
.banner {background: linear-gradient(90deg, #7C5CFF, #4F8CFF); padding: 26px 32px; border-radius: 16px; margin-bottom: 22px;}
.banner h1 {color: white; margin: 0; padding: 0; font-size: 2.1rem;}
.banner p {color: rgba(255,255,255,0.85); margin: 6px 0 0 0; font-size: 1rem;}
.metric-card {background: #1A1F2E; padding: 18px 20px; border-radius: 14px; box-shadow: 0 4px 14px rgba(0,0,0,0.35); margin-bottom: 14px;}
.metric-label {color: #9AA0B4; font-size: 0.9rem; margin-bottom: 4px;}
.metric-value {color: white; font-size: 2.2rem; font-weight: 700; line-height: 1.1;}
.result-badge {display: inline-block; padding: 10px 22px; border-radius: 30px; color: #101320; font-weight: 700; font-size: 1.2rem; margin-top: 10px;}
.stTabs [data-baseweb="tab"] {font-size: 1.05rem; padding: 10px 18px;}
.stButton button, .stDownloadButton button {border-radius: 10px; border: 1px solid #7C5CFF;}
</style>""")



def metric_card(label, value, color):
    html = '<div class="metric-card" style="border-top: 4px solid ' + color + ';">'
    html += '<div class="metric-label">' + label + '</div>'
    html += '<div class="metric-value">' + str(value) + '</div></div>'
    st.html(html)


def style_chart(fig):

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E6E6F0", size=14),
        title_font_size=18,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", y=-0.12),
    )
    return fig



#backend
def check_post(text):
    text = text.lower()
    bad_words = ["late", "worst", "refund", "crash", "broken", "never", "bad", "rude", "stuck"]
    good_words = ["love", "great", "good", "fast", "best", "happy", "thanks", "amazing"]

    bad_count = 0
    good_count = 0
    for word in bad_words:
        if word in text:
            bad_count += 1
    for word in good_words:
        if word in text:
            good_count += 1

    if bad_count > good_count:
        return "negative"
    elif good_count > bad_count:
        return "positive"
    else:
        return "neutral"



st.html(
    '<div class="banner"><h1>Brand Sentiment &amp; Complaint Clusterer</h1>'
    '<p>See how people feel about a brand and what they complain about the most.</p></div>'
)


st.sidebar.header("📁 Upload data")
uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type="csv")
st.sidebar.caption("Columns needed: text, sentiment. Optional: date, score, category")

df = None
has_date = False

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception:
        st.error("Could not read this file. Please upload a proper CSV file.")
        st.stop()

    if df.empty:
        st.error("The file is empty.")
        st.stop()

    if "text" not in df.columns or "sentiment" not in df.columns:
        st.error("The CSV must have these columns: text, sentiment")
        st.stop()


    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    valid_sentiments = ["positive", "neutral", "negative"]
    unknown_df = df[~df["sentiment"].isin(valid_sentiments)]
    if len(unknown_df) > 0:
        st.warning(f"{len(unknown_df)} rows have an unknown sentiment and will be ignored.")
        df = df[df["sentiment"].isin(valid_sentiments)]

    if "category" not in df.columns:
        df["category"] = ""
    df["category"] = df["category"].fillna("").astype(str)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        has_date = df["date"].notna().any()


tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🗂️ Complaint categories", "📋 Results table", "✍️ Try a post"])


with tab1:
    if df is None:
        st.info("Upload a CSV file in the sidebar to see the results.")
    else:
        total_posts = len(df)
        sentiment_counts = df["sentiment"].value_counts()

        pos_percent = sentiment_counts.get("positive", 0) / total_posts * 100
        neu_percent = sentiment_counts.get("neutral", 0) / total_posts * 100
        neg_percent = sentiment_counts.get("negative", 0) / total_posts * 100

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            metric_card("Posts analysed", total_posts, main_color)
        with col2:
            metric_card("Positive", f"{pos_percent:.0f}%", colors["positive"])
        with col3:
            metric_card("Neutral", f"{neu_percent:.0f}%", colors["neutral"])
        with col4:
            metric_card("Negative", f"{neg_percent:.0f}%", colors["negative"])

        left, right = st.columns(2)

        with left:
            pie_chart = px.pie(
                names=sentiment_counts.index,
                values=sentiment_counts.values,
                color=sentiment_counts.index,
                color_discrete_map=colors,
                hole=0.55,
                title="Sentiment split",
            )
            pie_chart.update_traces(textinfo="percent", textfont_size=15)
            st.plotly_chart(style_chart(pie_chart), width="stretch")

        with right:
            if has_date:
                temp_df = df.dropna(subset=["date"]).copy()
                temp_df["day"] = temp_df["date"].dt.date
                trend_df = temp_df.groupby(["day", "sentiment"]).size().unstack(fill_value=0).stack().reset_index(name="posts")

                line_chart = px.line(
                    trend_df,
                    x="day",
                    y="posts",
                    color="sentiment",
                    color_discrete_map=colors,
                    markers=True,
                    title="Posts per day",
                )
                line_chart.update_traces(line_width=3, marker_size=9)
                line_chart.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
                line_chart.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
                st.plotly_chart(style_chart(line_chart), width="stretch")
            else:
                st.info("Add a date column to see the trend over time.")



with tab2:
    if df is None:
        st.info("Upload a CSV file in the sidebar to see the complaint categories.")
    else:
        negative_df = df[(df["sentiment"] == "negative") & (df["category"] != "")]

        if negative_df.empty:
            st.info("No categorised complaints found in this file.")
        else:
            category_counts = negative_df["category"].value_counts().reset_index()
            category_counts.columns = ["category", "complaints"]

            bar_chart = px.bar(
                category_counts,
                x="complaints",
                y="category",
                orientation="h",
                color_discrete_sequence=[colors["negative"]],
                title="Complaints per category",
            )
            bar_chart.update_layout(yaxis={"categoryorder": "total ascending"})
            bar_chart.update_xaxes(dtick=1, gridcolor="rgba(255,255,255,0.08)")
            st.plotly_chart(style_chart(bar_chart), width="stretch")

            st.subheader("Example posts")
            for category_name in category_counts["category"]:
                category_posts = negative_df[negative_df["category"] == category_name]
                post_word = "post" if len(category_posts) == 1 else "posts"
                with st.expander(f"{category_name} ({len(category_posts)} {post_word})"):
                    for post in category_posts["text"].head(5):
                        st.write("- " + str(post))


with tab3:
    if df is None:
        st.info("Upload a CSV file in the sidebar to see the table.")
    else:
        f1, f2, f3 = st.columns(3)

        sentiment_choice = f1.selectbox("Sentiment", ["All"] + sorted(df["sentiment"].unique()))

        category_list = sorted([c for c in df["category"].unique() if c != ""])
        category_choice = f2.selectbox("Category", ["All"] + category_list)

        search_text = f3.text_input("Search in posts")

        filtered_df = df.copy()

        if sentiment_choice != "All":
            filtered_df = filtered_df[filtered_df["sentiment"] == sentiment_choice]

        if category_choice != "All":
            filtered_df = filtered_df[filtered_df["category"] == category_choice]

        if search_text != "":
            filtered_df = filtered_df[
                filtered_df["text"].astype(str).str.contains(search_text, case=False, regex=False)
            ]

        st.write(f"Showing {len(filtered_df)} of {len(df)} posts")

        
        show_df = filtered_df.copy()
        if "date" in show_df.columns:
            show_df["date"] = show_df["date"].dt.date
        st.dataframe(show_df, width="stretch")

        csv_data = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download as CSV", csv_data, "results.csv", "text/csv")


with tab4:
    st.write("Type a post and check its sentiment.")
    user_text = st.text_area("Post text", "My refund has still not arrived and support never replies")

    if st.button("Check sentiment"):
        if user_text.strip() == "":
            st.warning("Please type something first.")
        else:
            result = check_post(user_text)
            badge = '<div class="result-badge" style="background: ' + colors[result] + ';">'
            badge += result.upper() + '</div>'
            st.html(badge)