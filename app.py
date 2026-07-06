"""
app.py  –  ResearchLens Streamlit Dashboard
============================================
Run:  streamlit run app.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ── ensure src is importable ──────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import run_preprocessing
from src.embeddings import embed_dataframe
from src.clustering import cluster_embeddings
from src.topic_modeling import run_topic_modeling
from src.analytics import (
    compute_topic_trends,
    compute_cluster_stats,
    compute_topic_growth,
    evaluate_outlier_detection,
)

logging.basicConfig(level=logging.INFO)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchLens",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* dark gradient header */
.rl-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    padding: 2rem 2.5rem 1.5rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
}
.rl-header h1 { color: #e0d7ff; font-size: 2.6rem; font-weight: 700; margin: 0; }
.rl-header p  { color: #a89fd8; font-size: 1.05rem; margin: 0.3rem 0 0; }

/* metric cards */
[data-testid="metric-container"] {
    background: linear-gradient(145deg, #1a1a2e, #16213e);
    border: 1px solid #2d2d5e;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    box-shadow: 0 4px 15px rgba(0,0,0,0.35);
}
[data-testid="metric-container"] label { color: #9d8fd8 !important; font-size: 0.8rem !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #e8deff !important; font-size: 2rem !important; font-weight: 700 !important;
}

/* tab strip */
.stTabs [data-baseweb="tab-list"] {
    background: #0d0d1a;
    border-radius: 10px;
    padding: 4px;
    gap: 6px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #9d8fd8;
    border-radius: 8px;
    font-weight: 500;
    padding: 8px 18px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6c5ce7, #a29bfe) !important;
    color: white !important;
}

/* sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d1a 0%, #1a1a2e 100%);
    border-right: 1px solid #2d2d5e;
}
[data-testid="stSidebar"] * { color: #c4b5fd; }

/* dataframe */
.stDataFrame { border-radius: 10px; overflow: hidden; }

/* run button */
.stButton > button {
    background: linear-gradient(135deg, #6c5ce7, #a29bfe);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-size: 1rem;
    font-weight: 600;
    transition: all 0.3s ease;
    width: 100%;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(108,92,231,0.5);
}

body { background-color: #080814; }
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="rl-header">
  <h1>🔬 ResearchLens</h1>
  <p>Semantic Topic Discovery &amp; Anomaly Detection · Powered by Transformers + HDBSCAN</p>
</div>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar – configuration
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    csv_path = st.text_input(
        "CSV Path",
        value="data/research_papers.csv",
        help="Path to research papers CSV",
    )

    st.markdown("### Clustering")
    min_cluster_size = st.slider("Min Cluster Size", 5, 50, 10)
    min_samples = st.slider("Min Samples (HDBSCAN)", 2, 20, 5)
    reduction_method = st.selectbox("Dim Reduction", ["umap", "pca"], index=0)

    st.markdown("### Embedding")
    use_cache = st.checkbox("Use Embedding Cache", value=True)

    st.markdown("### Topics")
    top_n_keywords = st.slider("Keywords per Topic", 5, 20, 10)
    use_keybert = st.checkbox("Use KeyBERT (slower)", value=False)

    st.markdown("---")
    st.info("Generate dataset first:\n```\npython dataset_generator.py\n```")

# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline runner
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(csv_path, min_cluster_size, min_samples, reduction_method,
                 use_cache, top_n_keywords, use_keybert):
    progress = st.progress(0, text="🔄 Starting pipeline…")

    # 1. Preprocessing
    with st.spinner("📄 Loading & cleaning data…"):
        df = run_preprocessing(csv_path=csv_path)
    progress.progress(20, text="✅ Data loaded & cleaned")

    # 2. Embeddings
    with st.spinner("🧠 Generating semantic embeddings (this may take a minute)…"):
        df, embeddings = embed_dataframe(
            df, use_cache=use_cache, show_progress=False
        )
    progress.progress(55, text="✅ Embeddings generated")

    # 3. Clustering
    with st.spinner("🔵 Clustering with HDBSCAN…"):
        df = cluster_embeddings(
            df, embeddings,
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            reduction_method=reduction_method,
        )
    progress.progress(75, text="✅ Clusters identified")

    # 4. Topic modelling
    with st.spinner("🏷️ Extracting topic labels…"):
        df, keywords_per_cluster, label_per_cluster = run_topic_modeling(
            df, top_n_keywords=top_n_keywords, use_keybert=use_keybert
        )
    progress.progress(90, text="✅ Topics labelled")

    # 5. Analytics
    trend_long = compute_topic_growth(df)
    cluster_stats = compute_cluster_stats(df)
    eval_metrics = evaluate_outlier_detection(df)

    progress.progress(100, text="🎉 Pipeline complete!")
    return dict(
        df=df,
        keywords_per_cluster=keywords_per_cluster,
        label_per_cluster=label_per_cluster,
        trend_long=trend_long,
        cluster_stats=cluster_stats,
        eval_metrics=eval_metrics,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Run button
# ─────────────────────────────────────────────────────────────────────────────
col_btn, col_info = st.columns([1, 3])
with col_btn:
    run_clicked = st.button("🚀 Run Pipeline")

with col_info:
    if not Path(csv_path).exists():
        st.warning(f"⚠️ CSV not found at `{csv_path}`. Run `python dataset_generator.py` first.")
    else:
        st.success(f"✅ Dataset found at `{csv_path}`")

if run_clicked:
    if not Path(csv_path).exists():
        st.error("CSV file not found. Please generate the dataset first.")
    else:
        try:
            st.session_state.results = run_pipeline(
                csv_path, min_cluster_size, min_samples, reduction_method,
                use_cache, top_n_keywords, use_keybert,
            )
            st.success("✨ Pipeline finished! Explore the tabs below.")
        except Exception as e:
            st.error(f"Pipeline failed: {e}")
            st.exception(e)

# ─────────────────────────────────────────────────────────────────────────────
# Dashboard (only after pipeline runs)
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.results:
    R = st.session_state.results
    df = R["df"]
    kw = R["keywords_per_cluster"]
    lbl = R["label_per_cluster"]
    trend_long = R["trend_long"]
    stats = R["cluster_stats"]
    metrics = R["eval_metrics"]

    n_clusters = int((df["cluster_label"] >= 0).any() and df["cluster_label"].max() + 1)
    n_outliers = int(df["is_outlier"].sum())

    # ── Overview metrics ──────────────────────────────────────────────────────
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("📄 Papers Processed", f"{len(df):,}")
    m2.metric("🔵 Topics / Clusters", n_clusters)
    m3.metric("🔴 Outliers Detected", n_outliers)
    m4.metric("📅 Year Range", f"{df['year'].min()}–{df['year'].max()}")

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab_overview, tab_clusters, tab_topics, tab_trends, tab_outliers, tab_eval = st.tabs(
        ["🌐 Cluster Map", "📊 Overview", "🗂️ Topic Explorer", "📈 Trends", "🔬 Outliers", "🧠 Evaluation"]
    )

    # ── TAB 1: Cluster scatter ────────────────────────────────────────────────
    with tab_overview:
        st.subheader("Semantic Cluster Map")
        st.caption("Points coloured by cluster · Outliers shown in red · Hover for details")

        plot_df = df.copy()
        plot_df["display_label"] = plot_df["topic_label"].apply(
            lambda x: x[:35] + "…" if len(x) > 35 else x
        )
        # Separate outliers
        normal_df = plot_df[~plot_df["is_outlier"]]
        outlier_df = plot_df[plot_df["is_outlier"]]

        fig = px.scatter(
            normal_df, x="x", y="y",
            color="display_label",
            hover_data={"title": True, "year": True, "display_label": True,
                        "x": False, "y": False},
            labels={"display_label": "Topic"},
            opacity=0.75,
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig.add_scatter(
            x=outlier_df["x"], y=outlier_df["y"],
            mode="markers",
            marker=dict(color="red", size=7, symbol="x", opacity=0.8,
                        line=dict(width=1, color="darkred")),
            name="🔴 Outliers",
            hovertemplate="<b>%{customdata[0]}</b><br>Year: %{customdata[1]}<extra>Outlier</extra>",
            customdata=outlier_df[["title", "year"]].values,
        )
        fig.update_layout(
            plot_bgcolor="#0d0d1a",
            paper_bgcolor="#0d0d1a",
            font=dict(color="#c4b5fd"),
            legend=dict(bgcolor="#1a1a2e", bordercolor="#2d2d5e", borderwidth=1),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=600,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── TAB 2: Overview table ────────────────────────────────────────────────
    with tab_clusters:
        st.subheader("Cluster Summary")
        st.dataframe(
            stats.rename(columns={
                "cluster_label": "Cluster ID",
                "topic_label": "Topic Label",
                "size": "Papers",
                "outlier_count": "Outliers",
                "year_min": "First Year",
                "year_max": "Last Year",
                "avg_prob": "Avg Confidence",
            }),
            use_container_width=True,
            hide_index=True,
        )

        # Cluster size bar
        st.subheader("Papers per Cluster")
        bar_df = stats[stats["cluster_label"] >= 0].copy()
        fig2 = px.bar(
            bar_df, x="topic_label", y="size",
            color="size",
            color_continuous_scale="Viridis",
            labels={"topic_label": "Topic", "size": "Papers"},
        )
        fig2.update_layout(
            plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
            font=dict(color="#c4b5fd"),
            xaxis_tickangle=-35, height=420,
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── TAB 3: Topic Explorer ────────────────────────────────────────────────
    with tab_topics:
        st.subheader("Topic Explorer")
        valid_clusters = sorted([c for c in df["cluster_label"].unique() if c >= 0])
        cluster_options = {lbl.get(c, f"Topic {c}"): c for c in valid_clusters}
        selected_label = st.selectbox("Select a Topic", list(cluster_options.keys()))
        selected_cid = cluster_options[selected_label]

        col_kw, col_papers = st.columns([1, 2])
        with col_kw:
            st.markdown("#### 🔑 Top Keywords")
            keywords = kw.get(selected_cid, [])
            for i, k in enumerate(keywords, 1):
                st.markdown(f"`{i}.` **{k}**")

        with col_papers:
            st.markdown("#### 📄 Sample Papers")
            sample = df[df["cluster_label"] == selected_cid][["title", "year", "cluster_prob"]].head(10)
            sample.columns = ["Title", "Year", "Confidence"]
            sample["Confidence"] = sample["Confidence"].round(3)
            st.dataframe(sample, use_container_width=True, hide_index=True)

    # ── TAB 4: Trends ────────────────────────────────────────────────────────
    with tab_trends:
        st.subheader("Research Trend Analysis")
        st.caption("Topic proportion of papers published each year")

        # Filter to non-outlier topics for cleaner trend view
        trend_df_filtered = trend_long[trend_long["topic_label"] != "🔴 Outliers / Noise"]

        fig3 = px.area(
            trend_df_filtered, x="year", y="count",
            color="topic_label",
            labels={"count": "Papers", "year": "Year", "topic_label": "Topic"},
            color_discrete_sequence=px.colors.qualitative.Pastel,
            line_group="topic_label",
        )
        fig3.update_layout(
            plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
            font=dict(color="#c4b5fd"),
            legend=dict(bgcolor="#1a1a2e", bordercolor="#2d2d5e", borderwidth=1),
            height=500,
        )
        st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Raw Trend Data")
        trend_pivot = trend_df_filtered.pivot_table(
            index="year", columns="topic_label", values="count", fill_value=0
        ).reset_index()
        trend_pivot.columns.name = None
        st.dataframe(trend_pivot, use_container_width=True, hide_index=True)

    # ── TAB 5: Outliers ──────────────────────────────────────────────────────
    with tab_outliers:
        st.subheader("🔴 Outlier / Anomaly Analysis")
        st.info(
            "These papers were assigned to **no cluster** by HDBSCAN. "
            "They represent **rare, cross-domain, or emerging** research topics "
            "that don't fit the mainstream corpus."
        )

        outlier_df = df[df["is_outlier"]].copy()
        c1, c2 = st.columns(2)
        c1.metric("Total Outliers", len(outlier_df))
        c2.metric("Outlier Rate", f"{100*len(outlier_df)/max(1,len(df)):.1f}%")

        # Outlier type breakdown (if label_type available)
        if "label_type" in df.columns:
            type_counts = (
                outlier_df["label_type"].value_counts().reset_index()
            )
            type_counts.columns = ["Label Type", "Count"]
            fig4 = px.pie(
                type_counts, names="Label Type", values="Count",
                color_discrete_sequence=["#ff6b6b", "#ffa502", "#eccc68"],
                hole=0.45,
            )
            fig4.update_layout(
                plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                font=dict(color="#c4b5fd"),
                showlegend=True, height=300,
            )
            st.plotly_chart(fig4, use_container_width=True)

        st.markdown("#### Outlier Papers")
        cols_show = [c for c in ["paper_id", "title", "year", "domain", "label_type"] if c in outlier_df.columns]
        st.dataframe(outlier_df[cols_show].reset_index(drop=True),
                     use_container_width=True, hide_index=True)

    # ── TAB 6: Evaluation ────────────────────────────────────────────────────
    with tab_eval:
        st.subheader("🧠 Model Evaluation (Outlier Detection)")

        if "error" in metrics:
            st.warning(metrics["error"])
        else:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Precision", f"{metrics['precision']:.3f}")
            e2.metric("Recall",    f"{metrics['recall']:.3f}")
            e3.metric("F1 Score",  f"{metrics['f1']:.3f}")
            e4.metric("Accuracy",  f"{metrics['accuracy']:.3f}")

            st.markdown("#### Confusion Matrix")
            cm_data = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
            fig5 = go.Figure(
                data=go.Heatmap(
                    z=cm_data,
                    x=["Predicted Normal", "Predicted Outlier"],
                    y=["Actual Normal", "Actual Outlier"],
                    colorscale="Purples",
                    text=cm_data,
                    texttemplate="%{text}",
                    showscale=False,
                )
            )
            fig5.update_layout(
                plot_bgcolor="#0d0d1a", paper_bgcolor="#0d0d1a",
                font=dict(color="#c4b5fd"),
                height=320,
            )
            st.plotly_chart(fig5, use_container_width=True)

            st.markdown("#### Classification Report")
            st.code(metrics["classification_report"], language="text")

            st.markdown("#### Ground Truth vs Predicted")
            col_gt, col_pred = st.columns(2)
            col_gt.metric("Actual Outliers (ground truth)", metrics["total_actual_outliers"])
            col_pred.metric("Predicted Outliers (HDBSCAN)", metrics["total_predicted_outliers"])

else:
    # Placeholder when pipeline hasn't run
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align:center; padding: 4rem 0; color: #6c5ce7;">
            <h2>👆 Click <em>Run Pipeline</em> to start</h2>
            <p style="color:#9d8fd8; font-size:1rem;">
                Make sure <code>data/research_papers.csv</code> exists.<br>
                Generate it with: <code>python dataset_generator.py</code>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
