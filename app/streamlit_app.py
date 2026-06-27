import streamlit as st
import pandas as pd

from src.bm25_retrieve import load_chunks, build_index
from src.config import DATA_PROCESSED_DIR
from src.eval_utils import load_eval_results
from src.rag_answer import answer_question, retrieve_context
from src.risk_memo import generate_memo_answer
from src.rerank_retrieve import load_reranker
from src.retrieve import get_collection, load_model

st.set_page_config(page_title="FinReg Copilot", layout="wide")
st.title("FinReg Copilot")

CHUNKS_PATH = DATA_PROCESSED_DIR / "chunks.jsonl"


@st.cache_resource
def load_rag_systems():
    collection = get_collection()
    model = load_model()
    chunks = load_chunks(CHUNKS_PATH)
    bm25, bm25_chunks = build_index(chunks)
    reranker = load_reranker()
    return collection, model, bm25, bm25_chunks, reranker


@st.cache_data
def load_analytics_chunks():
    return load_chunks(CHUNKS_PATH)


tab_analytics, tab_copilot, tab_memo, tab_eval = st.tabs(
    ["Analytics", "Ask Copilot", "Risk Memo", "Eval"]
)

with tab_analytics:
    st.header("Corpus Analytics")

    chunks = load_analytics_chunks()
    if not chunks:
        st.warning("No analytics data found.")
    else:
        df = pd.DataFrame(chunks)

        total_records = len(df)
        chunked_records = (df["status"] == "chunked").sum()
        unique_sources = df["source_id"].nunique()
        avg_length = int(df["text_length"].mean())

        source_counts = df.groupby(["source_id", "title"]).size().reset_index(name="chunk_count")
        largest_source_row = source_counts.loc[source_counts["chunk_count"].idxmax()]

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Total records", total_records)
        col2.metric("Chunked", chunked_records)
        col3.metric("Unique sources", unique_sources)
        col4.metric("Avg text length", avg_length)
        col5.metric("Largest source", f"{largest_source_row['chunk_count']} chunks")
        col5.caption(largest_source_row["title"])

        summary = (
            df.groupby("source_id")
            .agg(
                title=("title", "first"),
                url=("url", "first"),
                chunk_count=("chunk_id", "count"),
                total_text_length=("text_length", "sum"),
                avg_text_length=("text_length", "mean"),
            )
            .reset_index()
            .sort_values("chunk_count", ascending=False)
        )
        summary["avg_text_length"] = summary["avg_text_length"].astype(int)

        st.subheader("Distribution by Source")
        chart_data = summary.set_index("title")["chunk_count"]
        st.bar_chart(chart_data)

        st.subheader("Source Details")
        filter_text = st.text_input("Фильтр по источнику:", key="analytics_filter")

        summary_display = summary.rename(columns={
            "source_id": "Source ID",
            "title": "Title",
            "url": "URL",
            "chunk_count": "Chunks",
            "total_text_length": "Total chars",
            "avg_text_length": "Avg chars",
        })

        if filter_text:
            mask = (
                summary_display["Source ID"].str.contains(filter_text, case=False, na=False)
                | summary_display["Title"].str.contains(filter_text, case=False, na=False)
                | summary_display["URL"].str.contains(filter_text, case=False, na=False)
            )
            summary_display = summary_display[mask]

        st.dataframe(
            summary_display.drop(columns=["URL"]),
            width="stretch",
        )

with tab_copilot:
    st.header("Задайте вопрос по материалам Банка России")

    question = st.text_area(
        "Ваш вопрос:",
        height=100,
        placeholder="Введите вопрос ...",
        key="copilot_question",
    )

    col1, col2 = st.columns(2)
    with col1:
        top_k = st.slider("top_k", 1, 10, 5, key="copilot_top_k")
    with col2:
        candidate_k = st.slider("candidate_k", 5, 50, 20, key="copilot_candidate_k")

    show_context = st.checkbox("Показать контекст", value=False, key="copilot_show_context")

    if st.button("Спросить", type="primary", key="copilot_submit"):
        if not question.strip():
            st.warning("Введите вопрос.")
            st.stop()

        with st.status("Ищу ответ ..."):
            try:
                collection, model, bm25, bm25_chunks, reranker = load_rag_systems()
                result = answer_question(
                    question=question.strip(),
                    top_k=top_k,
                    candidate_k=candidate_k,
                    include_context=show_context,
                    collection=collection,
                    model=model,
                    bm25=bm25,
                    bm25_chunks=bm25_chunks,
                    reranker=reranker,
                )
            except Exception as e:
                st.error(f"Ошибка: {e}")
                st.stop()

        st.subheader("Ответ")
        st.markdown(result["answer"])

        with st.expander("Источники"):
            for s in result["sources"]:
                st.markdown(
                    f"**{s['rank']}. {s['title']}**  \n"
                    f"{s['url']}  \n"
                    f"*chunk: {s['chunk_id']}*"
                )

        if show_context and "context" in result:
            with st.expander("Контекст"):
                st.text(result["context"])

with tab_memo:
    st.header("Риск-меморандум")

    topic = st.text_area(
        "Тема анализа:",
        height=100,
        placeholder="Введите тему для риск-меморандума ...",
        key="memo_topic",
    )

    col1, col2 = st.columns(2)
    with col1:
        top_k = st.slider("top_k", 1, 10, 5, key="memo_top_k")
    with col2:
        candidate_k = st.slider("candidate_k", 5, 50, 20, key="memo_candidate_k")

    show_context = st.checkbox("Показать контекст", value=False, key="memo_show_context")

    if st.button("Сформировать риск-мемо", type="primary", key="memo_submit"):
        if not topic.strip():
            st.warning("Введите тему.")
            st.stop()

        with st.status("Формирую риск-меморандум ..."):
            try:
                collection, model, bm25, bm25_chunks, reranker = load_rag_systems()
                ctx = retrieve_context(
                    question=topic.strip(),
                    top_k=top_k,
                    candidate_k=candidate_k,
                    collection=collection,
                    model=model,
                    bm25=bm25,
                    bm25_chunks=bm25_chunks,
                    reranker=reranker,
                )
                memo = generate_memo_answer(topic.strip(), ctx["context"])
            except Exception as e:
                st.error(f"Ошибка: {e}")
                st.stop()

        st.markdown(memo)

        with st.expander("Источники"):
            for s in ctx["sources"]:
                st.markdown(
                    f"**{s['rank']}. {s['title']}**  \n"
                    f"{s['url']}  \n"
                    f"*chunk: {s['chunk_id']}*"
                )

        if show_context:
            with st.expander("Контекст"):
                st.text(ctx["context"])

with tab_eval:

    def format_score(result: dict) -> str:
        for key in ["reranker_score", "rrf_score", "similarity", "score", "distance"]:
            if key in result and result[key] is not None:
                value = result[key]
                if isinstance(value, (int, float)):
                    return f"{key}: {value:.4f}"
                return f"{key}: {value}"
        return "—"

    st.header("Evaluation")

    results = load_eval_results()

    if all(v is None for v in results.values()):
        st.error("No evaluation result files found in evals/. Run evaluation scripts first.")
        st.stop()

    best_method = None
    best_mrr = -1.0
    for name, data in results.items():
        if data is not None:
            mrr = data["metrics"]["mrr"]
            if mrr > best_mrr:
                best_mrr = mrr
                best_method = name

    if best_method:
        st.success(f"Best method: **{best_method}** (MRR = {best_mrr:.4f})")

    metrics_rows = []
    for name, data in results.items():
        if data is not None:
            m = data["metrics"]
            metrics_rows.append(
                {
                    "Method": name,
                    "Hit@1": m["hit_at_1"],
                    "Hit@3": m["hit_at_3"],
                    "Hit@5": m["hit_at_5"],
                    "MRR": m["mrr"],
                    "Mean Rank": m["mean_first_relevant_rank"],
                    "Queries": m["total_queries"],
                }
            )
        else:
            metrics_rows.append(
                {
                    "Method": name,
                    "Hit@1": "—",
                    "Hit@3": "—",
                    "Hit@5": "—",
                    "MRR": "—",
                    "Mean Rank": "—",
                    "Queries": "—",
                }
            )

    st.subheader("Metrics Comparison")
    st.dataframe(metrics_rows, width="stretch")

    st.subheader("Per-Query Details")
    for method_name in ["Dense", "BM25", "Hybrid", "Reranked"]:
        data = results[method_name]
        with st.expander(f"{method_name}"):
            if data is None:
                st.warning(f"File not found for {method_name}.")
                continue

            queries = data["queries"]
            for q in queries:
                label = f"{q['id']} — {q['category']}"
                with st.expander(label):
                    st.markdown(f"**Query:** {q['query']}")
                    expected = ", ".join(q["expected_source_ids"])
                    st.markdown(f"**Expected source IDs:** `{expected}`")
                    st.markdown(f"**First relevant rank:** {q['first_relevant_rank']}")

                    top5_rows = []
                    for r in q["top_5"]:
                        title = r["title"]
                        if len(title) > 60:
                            title = title[:60] + "…"
                        top5_rows.append(
                            {
                                "Rank": r["rank"],
                                "Source ID": r["source_id"],
                                "Title": title,
                                "Score": format_score(r),
                            }
                        )
                    st.dataframe(top5_rows, width="stretch")
