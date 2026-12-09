"""Enhanced Streamlit dashboard for Movie Review Sentiment Analysis."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
import html

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.inference import PredictionResult, load_model_bundle, predict_batch, predict_single
from src.preprocessing import normalize_token
from train_model import train_and_export

DATA_PATH = Path(__file__).resolve().parent / "movie_reviews.csv"

st.set_page_config(
    page_title="CineSense | Movie Review Sentiment Dashboard",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-banner {
    padding: 1.35rem 1.75rem;
    border-radius: 14px;
    background: linear-gradient(120deg, rgba(99, 102, 241, 0.16), rgba(16, 185, 129, 0.10));
    border: 1px solid rgba(148, 163, 184, 0.25);
    margin-bottom: 1.25rem;
}
.hero-title {
    font-size: 1.9rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.02em;
}
.hero-subtitle {
    margin: 0.3rem 0 0 0;
    opacity: 0.82;
    font-size: 0.98rem;
}
.sentiment-card {
    padding: 1.25rem 1.5rem;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.25);
    margin-bottom: 1rem;
}
.sentiment-positive {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(16, 185, 129, 0.04));
    border-left: 6px solid #10b981;
}
.sentiment-negative {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.18), rgba(239, 68, 68, 0.04));
    border-left: 6px solid #ef4444;
}
.sentiment-neutral {
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.18), rgba(245, 158, 11, 0.04));
    border-left: 6px solid #f59e0b;
}
.badge-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    opacity: 0.78;
    margin-bottom: 0.2rem;
}
.badge-value {
    font-size: 2rem;
    font-weight: 800;
    margin: 0;
}
.highlighted-review {
    padding: 1rem 1.15rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.25);
    background-color: rgba(148, 163, 184, 0.06);
    line-height: 1.85;
    font-size: 1rem;
}
.hl-pos {
    background-color: rgba(16, 185, 129, 0.22);
    border-bottom: 2px solid #10b981;
    padding: 0.08rem 0.3rem;
    border-radius: 5px;
    font-weight: 600;
}
.hl-neg {
    background-color: rgba(239, 68, 68, 0.22);
    border-bottom: 2px solid #ef4444;
    padding: 0.08rem 0.3rem;
    border-radius: 5px;
    font-weight: 600;
}
.token-chip {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    margin: 0.15rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-family: monospace;
    background-color: rgba(100, 116, 139, 0.16);
}
</style>
"""

SAMPLE_REVIEWS = {
    "Strong Positive": "This movie was fantastic, the acting was superb, and the direction was flawless. A must watch for any movie lover.",
    "Strong Negative": "The film was boring, the dialogue was cringeworthy, and the plot made no sense. A complete waste of time.",
    "Heartwarming Case": "A heartwarming story that made me smile the whole time.",
    "Negation Case": "Not good at all, I did not enjoy the pacing and cannot recommend this film.",
    "Mixed Review": "The cinematography was stunning and the soundtrack was great, though the ending felt a little slow.",
}


@st.cache_resource
def get_bundle() -> Dict[str, Any]:
    """Load cached trained model bundle."""
    return load_model_bundle()


@st.cache_data
def get_reviews_dataset() -> pd.DataFrame:
    """Load movie reviews dataset for exploration."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame(columns=["review", "sentiment"])


def init_session_state() -> None:
    """Initialize Streamlit session state defaults."""
    if "review_input" not in st.session_state:
        st.session_state["review_input"] = SAMPLE_REVIEWS["Strong Positive"]
    if "history" not in st.session_state:
        st.session_state["history"] = []


def highlight_review_tokens(raw_text: str, feature_weights: Dict[str, float]) -> str:
    """Build safe HTML highlighting positive and negative driver words inline."""
    rendered_parts: List[str] = []
    for word in raw_text.split():
        escaped = html.escape(word)
        stripped = "".join(ch for ch in word.lower() if ch.isalpha())
        candidates = [stripped, normalize_token(stripped)] if stripped else []
        weight = 0.0
        for cand in candidates:
            if cand in feature_weights:
                weight = feature_weights[cand]
                break

        if weight > 0.25:
            rendered_parts.append(f"<span class='hl-pos' title='Positive driver ({weight:+.2f})'>{escaped}</span>")
        elif weight < -0.25:
            rendered_parts.append(f"<span class='hl-neg' title='Negative driver ({weight:+.2f})'>{escaped}</span>")
        else:
            rendered_parts.append(escaped)
    return " ".join(rendered_parts)


def render_confidence_gauge(result: PredictionResult) -> go.Figure:
    """Create a sleek confidence gauge chart."""
    bar_color = "#10b981" if result.sentiment == "Positive" else ("#ef4444" if result.sentiment == "Negative" else "#f59e0b")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(result.confidence * 100, 1),
            number={"suffix": "%", "font": {"size": 30}},
            title={"text": "Prediction Confidence", "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "bgcolor": "rgba(148, 163, 184, 0.12)",
                "steps": [
                    {"range": [0, 60], "color": "rgba(245, 158, 11, 0.12)"},
                    {"range": [60, 80], "color": "rgba(99, 102, 241, 0.12)"},
                    {"range": [80, 100], "color": "rgba(16, 185, 129, 0.12)"},
                ],
            },
        )
    )
    fig.update_layout(height=210, margin=dict(l=18, r=18, t=38, b=8))
    return fig


def render_prediction_overview(
    result: PredictionResult,
    feature_weights: Dict[str, float],
    low_conf_threshold: float,
    show_oov_warning: bool,
) -> None:
    """Render sentiment verdict card, confidence gauge, and inline highlights."""
    if result.sentiment == "Positive":
        css_class, emoji = "sentiment-positive", "👍"
    elif result.sentiment == "Negative":
        css_class, emoji = "sentiment-negative", "👎"
    else:
        css_class, emoji = "sentiment-neutral", "⚖️"

    left_col, right_col = st.columns([1.35, 1])

    with left_col:
        st.markdown(
            f"""
            <div class="sentiment-card {css_class}">
                <div class="badge-label">Predicted Sentiment</div>
                <div class="badge-value">{emoji} {result.sentiment}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Positive Score", f"{result.pos_probability * 100:.1f}%")
        m2.metric("Negative Score", f"{result.neg_probability * 100:.1f}%")
        m3.metric("Vocab Match", f"{result.vocab_coverage * 100:.0f}%")

        st.markdown("**Highlighted Sentiment Drivers in Review**")
        highlighted_html = highlight_review_tokens(result.raw_text, feature_weights)
        st.markdown(f"<div class='highlighted-review'>{highlighted_html}</div>", unsafe_allow_html=True)

    with right_col:
        st.plotly_chart(render_confidence_gauge(result), use_container_width=True)

        split_df = pd.DataFrame(
            {
                "Sentiment": ["Positive", "Negative"],
                "Probability": [result.pos_probability * 100, result.neg_probability * 100],
            }
        )
        fig_split = px.bar(
            split_df,
            x="Probability",
            y="Sentiment",
            orientation="h",
            color="Sentiment",
            color_discrete_map={"Positive": "#10b981", "Negative": "#ef4444"},
            range_x=[0, 100],
            text=split_df["Probability"].map(lambda v: f"{v:.1f}%"),
        )
        fig_split.update_layout(
            height=135,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False,
            xaxis_title=None,
            yaxis_title=None,
        )
        st.plotly_chart(fig_split, use_container_width=True)

    if result.sentiment == "Neutral / Insufficient Text":
        st.warning("Enter descriptive words so the sentiment classifier can score this review.")
    else:
        if result.confidence < low_conf_threshold:
            st.info(
                f"Confidence ({result.confidence * 100:.1f}%) is below your alert threshold "
                f"({low_conf_threshold * 100:.0f}%), indicating mixed or borderline phrasing."
            )
        if show_oov_warning and result.vocab_coverage < 0.25:
            st.warning(
                "Low vocabulary overlap: fewer than 25% of cleaned words matched the trained vocabulary."
            )


def render_explainability(result: PredictionResult) -> None:
    """Render word impact chart and token breakdown."""
    c1, c2 = st.columns([1.25, 1])

    with c1:
        st.subheader("Word Impact Breakdown")
        if result.term_contributions:
            top_terms = result.term_contributions[:12]
            contrib_df = pd.DataFrame(top_terms, columns=["Term", "Impact"])
            contrib_df["Direction"] = contrib_df["Impact"].apply(
                lambda x: "Positive" if x >= 0 else "Negative"
            )
            contrib_df = contrib_df.sort_values("Impact")

            fig = px.bar(
                contrib_df,
                x="Impact",
                y="Term",
                color="Direction",
                orientation="h",
                color_discrete_map={"Positive": "#10b981", "Negative": "#ef4444"},
                title="Top Terms Driving This Verdict (+ Positive / - Negative)",
            )
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No vocabulary terms from this review matched the active model.")

    with c2:
        st.subheader("Token Inspection")
        st.markdown("**Cleaned Text:**")
        st.code(result.cleaned_text or "(empty after cleaning)", language=None)

        st.markdown(f"**Matched Vocabulary Terms ({len(result.matched_terms)}):**")
        if result.matched_terms:
            chips = "".join(f"<span class='token-chip'>{html.escape(t)}</span>" for t in result.matched_terms)
            st.markdown(chips, unsafe_allow_html=True)
        else:
            st.caption("None")

        with st.expander(f"Unmatched / Out-of-Vocabulary Tokens ({len(result.oov_tokens)})"):
            if result.oov_tokens:
                oov_chips = "".join(f"<span class='token-chip'>{html.escape(t)}</span>" for t in result.oov_tokens)
                st.markdown(oov_chips, unsafe_allow_html=True)
            else:
                st.caption("All cleaned tokens matched the vocabulary.")


def render_single_analyzer_tab(
    model_name: str,
    model_entry: Dict[str, Any],
    low_conf_threshold: float,
    show_oov_warning: bool,
) -> None:
    """Render Tab 1: Interactive Single Review Analyzer."""
    st.subheader("Live Review Sentiment Analyzer")
    st.caption("Pick a preset review or write your own to see sentiment scores, inline word highlights, and term impacts.")

    btn_cols = st.columns(len(SAMPLE_REVIEWS))
    for idx, (label, text) in enumerate(SAMPLE_REVIEWS.items()):
        if btn_cols[idx].button(label, key=f"sample_{idx}", use_container_width=True):
            st.session_state["review_input"] = text

    review_text = st.text_area(
        "Movie Review Text",
        key="review_input",
        height=125,
        placeholder="Type or paste a movie review here...",
    )

    c_pred, c_save, c_clear = st.columns([1.2, 1.2, 0.8])
    analyze_clicked = c_pred.button("Analyze Review", type="primary", use_container_width=True)
    save_clicked = c_save.button("Analyze & Save to History", use_container_width=True)
    if c_clear.button("Clear", use_container_width=True):
        st.session_state["review_input"] = ""
        st.rerun()

    if review_text.strip():
        result = predict_single(review_text, model_entry)
        render_prediction_overview(
            result,
            model_entry["feature_weights"],
            low_conf_threshold,
            show_oov_warning,
        )
        st.divider()
        render_explainability(result)

        if save_clicked or (analyze_clicked and not st.session_state["history"]):
            st.session_state["history"].insert(
                0,
                {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Model": model_name,
                    "Sentiment": result.sentiment,
                    "Confidence": round(result.confidence, 4),
                    "Vocab Match": round(result.vocab_coverage, 4),
                    "Review": review_text.strip(),
                },
            )
            if save_clicked:
                st.success("Saved to History.")
    else:
        st.info("Enter a movie review above to view sentiment analysis.")


def render_batch_tab(model_entry: Dict[str, Any]) -> None:
    """Render Tab 2: Batch CSV Sentiment Scoring & Visual Dashboard."""
    st.subheader("Batch Review Analyzer")
    st.caption("Upload a CSV of movie reviews to score every row, explore sentiment distribution, and export results.")

    sample_csv = pd.DataFrame(
        {
            "review": [
                "This movie was fantastic and I loved every scene.",
                "The movie was extremely boring and disappointing.",
                "A heartwarming story that made me smile the whole time.",
                "Not good at all, I regret watching this film.",
                "Brilliant cinematography and unforgettable soundtrack.",
            ]
        }
    ).to_csv(index=False)

    st.download_button(
        "Download Sample CSV Template",
        data=sample_csv,
        file_name="sample_movie_reviews.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is None:
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    if df.empty:
        st.warning("The uploaded CSV file is empty.")
        return

    text_cols = [c for c in df.columns if df[c].dtype == object] or list(df.columns)
    default_idx = text_cols.index("review") if "review" in text_cols else 0
    selected_col = st.selectbox("Column containing review text", text_cols, index=default_idx)

    if st.button("Score All Reviews", type="primary"):
        st.session_state["batch_results"] = predict_batch(df, selected_col, model_entry)

    scored_df = st.session_state.get("batch_results")
    if scored_df is not None:
        total = len(scored_df)
        pos_count = int((scored_df["predicted_sentiment"] == "Positive").sum())
        neg_count = int((scored_df["predicted_sentiment"] == "Negative").sum())
        avg_conf = float(scored_df["confidence"].mean())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Reviews", total)
        k2.metric("Positive", f"{pos_count} ({pos_count / total * 100:.1f}%)")
        k3.metric("Negative", f"{neg_count} ({neg_count / total * 100:.1f}%)")
        k4.metric("Avg Confidence", f"{avg_conf * 100:.1f}%")

        v1, v2 = st.columns(2)
        with v1:
            fig_pie = px.pie(
                scored_df,
                names="predicted_sentiment",
                hole=0.55,
                title="Sentiment Split",
                color="predicted_sentiment",
                color_discrete_map={
                    "Positive": "#10b981",
                    "Negative": "#ef4444",
                    "Insufficient Text": "#f59e0b",
                },
            )
            fig_pie.update_layout(height=320)
            st.plotly_chart(fig_pie, use_container_width=True)

        with v2:
            fig_hist = px.histogram(
                scored_df,
                x="confidence",
                color="predicted_sentiment",
                nbins=15,
                title="Confidence Distribution",
                color_discrete_map={
                    "Positive": "#10b981",
                    "Negative": "#ef4444",
                    "Insufficient Text": "#f59e0b",
                },
            )
            fig_hist.update_layout(height=320, xaxis_range=[0.5, 1.0])
            st.plotly_chart(fig_hist, use_container_width=True)

        f1, f2, f3 = st.columns([1, 1, 1.2])
        sentiment_filter = f1.radio("Filter Sentiment", ["All", "Positive", "Negative"], horizontal=True)
        min_conf = f2.slider("Minimum Confidence", 0.50, 1.00, 0.50, 0.05)
        search_q = f3.text_input("Search Reviews", placeholder="Filter by keyword...")

        view_df = scored_df[scored_df["confidence"] >= min_conf]
        if sentiment_filter != "All":
            view_df = view_df[view_df["predicted_sentiment"] == sentiment_filter]
        if search_q.strip() and selected_col in view_df.columns:
            view_df = view_df[
                view_df[selected_col].fillna("").astype(str).str.contains(search_q.strip(), case=False, regex=False)
            ]

        st.dataframe(view_df, use_container_width=True)
        st.download_button(
            "Download Scored CSV",
            data=scored_df.to_csv(index=False),
            file_name="movie_reviews_predictions.csv",
            mime="text/csv",
        )


def render_explorer_tab(bundle: Dict[str, Any], model_entry: Dict[str, Any]) -> None:
    """Render Tab 3: Vocabulary & Review Dataset Explorer (no accuracy/eval metrics)."""
    st.subheader("Sentiment Drivers & Review Explorer")
    summary = bundle["dataset_summary"]
    reviews_df = get_reviews_dataset()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Catalog Reviews", summary["total_rows"])
    k2.metric("Positive Reviews", summary["class_counts"].get("Positive", 0))
    k3.metric("Negative Reviews", summary["class_counts"].get("Negative", 0))
    k4.metric("Vocabulary Terms", model_entry["vocab_size"])

    w1, w2 = st.columns(2)
    with w1:
        pos_feat_df = pd.DataFrame(model_entry["top_positive_features"], columns=["Term", "Weight"])
        fig_pos = px.bar(
            pos_feat_df.sort_values("Weight"),
            x="Weight",
            y="Term",
            orientation="h",
            title="Top 15 Positive Sentiment Words",
            color_discrete_sequence=["#10b981"],
        )
        fig_pos.update_layout(height=390)
        st.plotly_chart(fig_pos, use_container_width=True)

    with w2:
        neg_feat_df = pd.DataFrame(model_entry["top_negative_features"], columns=["Term", "Weight"])
        neg_feat_df["Magnitude"] = neg_feat_df["Weight"].abs()
        fig_neg = px.bar(
            neg_feat_df.sort_values("Magnitude"),
            x="Magnitude",
            y="Term",
            orientation="h",
            title="Top 15 Negative Sentiment Words",
            color_discrete_sequence=["#ef4444"],
        )
        fig_neg.update_layout(height=390)
        st.plotly_chart(fig_neg, use_container_width=True)

    st.divider()
    st.subheader("Word Polarity Lookup")
    lookup_term = st.text_input("Check how the active model scores a word or phrase", placeholder="e.g. superb, boring, not good")
    if lookup_term.strip():
        key = lookup_term.strip().lower()
        weights = model_entry["feature_weights"]
        norm_key = normalize_token(key)
        matched_key = key if key in weights else (norm_key if norm_key in weights else None)
        if matched_key:
            val = weights[matched_key]
            polarity = "Positive" if val >= 0 else "Negative"
            st.success(f"**{matched_key}** leans **{polarity}** with learned weight `{val:+.3f}`.")
        else:
            st.info(f"`{key}` is not in the active model's vocabulary.")

    if not reviews_df.empty:
        st.divider()
        st.subheader("Browse Reviews Catalog")
        c_sent, c_search = st.columns([1, 2])
        cat_sent = c_sent.selectbox("Filter by Sentiment", ["All", "Positive", "Negative"])
        cat_query = c_search.text_input("Keyword filter", placeholder="e.g. cinematography, pacing, acting")

        filtered_reviews = reviews_df
        if cat_sent != "All":
            filtered_reviews = filtered_reviews[filtered_reviews["sentiment"] == cat_sent]
        if cat_query.strip():
            filtered_reviews = filtered_reviews[
                filtered_reviews["review"].str.contains(cat_query.strip(), case=False, regex=False, na=False)
            ]
        st.caption(f"Showing {min(len(filtered_reviews), 100)} of {len(filtered_reviews)} matching reviews")
        st.dataframe(filtered_reviews.head(100), use_container_width=True)


def render_history_tab() -> None:
    """Render Tab 4: Session Review History & Trend."""
    st.subheader("Session Analysis History")
    history = st.session_state["history"]
    if not history:
        st.info("No reviews saved yet. Click 'Analyze & Save to History' on the Live Review Analyzer tab.")
        return

    hist_df = pd.DataFrame(history)
    pos_n = int((hist_df["Sentiment"] == "Positive").sum())
    neg_n = int((hist_df["Sentiment"] == "Negative").sum())
    avg_c = float(hist_df["Confidence"].mean())

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Saved Reviews", len(hist_df))
    h2.metric("Positive", pos_n)
    h3.metric("Negative", neg_n)
    h4.metric("Avg Confidence", f"{avg_c * 100:.1f}%")

    if len(hist_df) >= 2:
        fig_hist_split = px.pie(
            hist_df,
            names="Sentiment",
            hole=0.55,
            title="Session Sentiment Breakdown",
            color="Sentiment",
            color_discrete_map={"Positive": "#10b981", "Negative": "#ef4444"},
        )
        fig_hist_split.update_layout(height=280)
        st.plotly_chart(fig_hist_split, use_container_width=True)

    st.dataframe(hist_df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Export History as CSV",
            data=hist_df.to_csv(index=False),
            file_name="review_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        if st.button("Clear History", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()


def main() -> None:
    """Main Streamlit dashboard entrypoint."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    bundle = get_bundle()
    model_names = list(bundle["models"].keys())
    default_idx = model_names.index(bundle["default_model_name"])

    with st.sidebar:
        st.title("🎬 CineSense Controls")
        selected_model = st.selectbox("Sentiment Model", model_names, index=default_idx)
        model_entry = bundle["models"][selected_model]

        st.metric("Vocabulary Size", model_entry["vocab_size"])

        st.divider()
        low_conf_threshold = st.slider(
            "Low Confidence Alert Threshold",
            min_value=0.50,
            max_value=0.90,
            value=0.65,
            step=0.05,
        )
        show_oov_warning = st.checkbox("Show Low Vocab Match Warning", value=True)

        st.divider()
        st.metric("Session Saved Reviews", len(st.session_state["history"]))

        if st.button("Refresh Trained Models", use_container_width=True):
            with st.spinner("Refreshing models..."):
                train_and_export()
                st.cache_resource.clear()
            st.success("Models refreshed.")
            st.rerun()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🎬 CineSense — Movie Review Sentiment Dashboard</div>
            <p class="hero-subtitle">Instant review polarity scoring, word-level sentiment highlights, batch CSV analysis, and vocabulary exploration.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎯 Live Review Analyzer",
            "📂 Batch CSV Analyzer",
            "📊 Vocabulary & Review Explorer",
            "🕘 History",
        ]
    )

    with tab1:
        render_single_analyzer_tab(selected_model, model_entry, low_conf_threshold, show_oov_warning)
    with tab2:
        render_batch_tab(model_entry)
    with tab3:
        render_explorer_tab(bundle, model_entry)
    with tab4:
        render_history_tab()


if __name__ == "__main__":
    main()
