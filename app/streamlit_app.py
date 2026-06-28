import streamlit as st
import pandas as pd

from src.bm25_retrieve import load_chunks, build_index
from src.config import kb_processed_dir, kb_reports_dir
from src.eval_utils import load_eval_results, load_answer_eval_results
from src.knowledge_base import available_knowledge_bases, load_knowledge_base
from src.llm import PolicyBlockedError, get_provider_label, try_resolve_llm_config
from src.rag_answer import answer_question, retrieve_context
from src.risk_memo import generate_memo_answer
from src.rerank_retrieve import load_reranker
from src.retrieve import get_collection, load_model

st.set_page_config(page_title="FinReg Copilot", layout="wide")
st.title("FinReg Copilot")

kb_paths = available_knowledge_bases()
kb_configs = [load_knowledge_base(path) for path in kb_paths]

if not kb_configs:
    st.sidebar.error("No knowledge base configs found.")
    st.stop()

selected_kb = st.sidebar.selectbox(
    "Knowledge Base",
    options=kb_configs,
    format_func=lambda kb: kb["name"],
)

selected_kb_id = selected_kb["id"]

st.caption(
    f"AI assistant for curated knowledge bases \u2022 Current: {selected_kb['name']}"
)

with st.sidebar.expander("Knowledge Base Policy", expanded=False):
    visibility = selected_kb.get("visibility", "unknown")
    llm_policy = selected_kb.get("llm_policy", {})
    allow_cloud = llm_policy.get("allow_cloud", False)
    allow_local = llm_policy.get("allow_local", True)

    st.markdown(f"**Visibility:** {visibility}")
    st.markdown(f"**Cloud LLM:** {'✅ Allowed' if allow_cloud else '❌ Blocked'}")
    st.markdown(f"**Local LLM:** {'✅ Allowed' if allow_local else '❌ Blocked'}")

    active_provider = get_provider_label(llm_policy)
    st.markdown(f"**Active provider:** {active_provider}")

    readiness = try_resolve_llm_config(llm_policy)
    if readiness.get("configured"):
        st.markdown(f"**Provider config:** ✅ Ready")
    else:
        details = readiness.get("details", "Unknown").replace("\n", "  \n")
        st.markdown(f"**Provider config:** ❌ Incomplete")
        st.caption(details)


@st.cache_resource
def load_rag_systems(kb_id: str):
    processed_dir = kb_processed_dir(kb_id)
    chunks_path = processed_dir / "chunks.jsonl"

    collection = get_collection(kb_id=kb_id)
    model = load_model()
    chunks = load_chunks(chunks_path)
    bm25, bm25_chunks = build_index(chunks)
    reranker = load_reranker()
    return collection, model, bm25, bm25_chunks, reranker


@st.cache_data
def load_analytics_chunks(kb_id: str):
    chunks_path = kb_processed_dir(kb_id) / "chunks.jsonl"
    return load_chunks(chunks_path)


def _render_retrieval_settings(key_prefix: str) -> tuple[int, int]:
    """Render analysis depth selector + optional advanced sliders; return (top_k, candidate_k)."""
    PRESETS = {
        "Quick": (3, 10),
        "Balanced (recommended)": (5, 20),
        "Deep analysis": (8, 40),
    }

    depth = st.radio(
        "Глубина анализа",
        ["Quick", "Balanced (recommended)", "Deep analysis"],
        index=1,
        key=f"{key_prefix}_depth",
        horizontal=True,
    )

    st.caption(
        "Choose how thoroughly the knowledge base should be searched "
        "before generating an answer."
    )

    captions = {
        "Quick": "Faster responses using fewer relevant documents.",
        "Balanced (recommended)": "Recommended for most everyday questions.",
        "Deep analysis": "Searches more documents before generating the answer.",
    }
    st.caption(captions[depth])

    top_k, candidate_k = PRESETS[depth]

    show_advanced = st.checkbox(
        "Show advanced retrieval settings",
        value=False,
        key=f"{key_prefix}_advanced",
    )

    if show_advanced:
        st.caption("Advanced settings allow manual tuning of retrieval parameters.")
        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider("Retrieved passages", 1, 10, top_k, key=f"{key_prefix}_top_k")
        with col2:
            candidate_k = st.slider(
                "Search breadth", 5, 50, candidate_k, key=f"{key_prefix}_candidate_k"
            )

    return top_k, candidate_k


tab_analytics, tab_copilot, tab_memo, tab_eval = st.tabs(
    ["Analytics", "Ask Copilot", "Risk Memo", "Eval"]
)

with tab_analytics:
    st.header("Corpus Analytics")

    chunks = load_analytics_chunks(selected_kb_id)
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
    st.header("Задайте вопрос по демонстрационной базе знаний")
    st.caption(
        "Questions are answered using the current demonstration knowledge base."
    )

    question = st.text_area(
        "Ваш вопрос:",
        height=100,
        placeholder="Введите вопрос ...",
        key="copilot_question",
    )

    top_k, candidate_k = _render_retrieval_settings("copilot")

    show_context = st.checkbox("Показать контекст", value=False, key="copilot_show_context")

    if st.button("Спросить", type="primary", key="copilot_submit"):
        if not question.strip():
            st.warning("Введите вопрос.")
            st.stop()

        with st.status("Ищу ответ ..."):
            try:
                collection, model, bm25, bm25_chunks, reranker = load_rag_systems(selected_kb_id)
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
                    llm_policy=selected_kb.get("llm_policy"),
                )
            except PolicyBlockedError as e:
                st.error(str(e))
                st.stop()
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
    st.caption(
        "Risk memos are generated using evidence retrieved from the current demonstration knowledge base."
    )

    topic = st.text_area(
        "Тема анализа:",
        height=100,
        placeholder="Введите тему для риск-меморандума ...",
        key="memo_topic",
    )

    top_k, candidate_k = _render_retrieval_settings("memo")

    show_context = st.checkbox("Показать контекст", value=False, key="memo_show_context")

    if st.button("Сформировать риск-мемо", type="primary", key="memo_submit"):
        if not topic.strip():
            st.warning("Введите тему.")
            st.stop()

        with st.status("Формирую риск-меморандум ..."):
            try:
                collection, model, bm25, bm25_chunks, reranker = load_rag_systems(selected_kb_id)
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
                memo = generate_memo_answer(
                    topic.strip(), ctx["context"],
                    llm_policy=selected_kb.get("llm_policy"),
                )
            except PolicyBlockedError as e:
                st.error(str(e))
                st.stop()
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

    eval_dir = kb_reports_dir(selected_kb_id)
    results = load_eval_results(eval_dir)
    if all(v is None for v in results.values()):
        results = load_eval_results()

    if all(v is None for v in results.values()):
        st.error("No evaluation result files found in evals/ or KB reports dir. Run evaluation scripts first.")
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

    st.divider()
    st.subheader("Answer Evaluation")

    answer_data = load_answer_eval_results(eval_dir)
    if answer_data is None:
        answer_data = load_answer_eval_results()
    if answer_data is None:
        st.warning(
            "No answer evaluation file found. "
            "Run `python -m src.eval_answers` first."
        )
    else:
        s = answer_data["summary"]
        queries = answer_data["queries"]

        annotated = sum(
            1 for q in queries
            if q["annotation"]["grounded"] is not None
            or q["annotation"]["completeness"] is not None
            or q["annotation"]["usefulness"] is not None
        )

        grounded_true = sum(1 for q in queries if q["annotation"]["grounded"] is True)
        grounded_total = sum(1 for q in queries if q["annotation"]["grounded"] is not None)
        grounded_pct = f"{100 * grounded_true // grounded_total}%" if grounded_total > 0 else "\u2014"

        comp_vals = [
            q["annotation"]["completeness"]
            for q in queries
            if q["annotation"]["completeness"] is not None
        ]
        avg_comp = f"{sum(comp_vals) / len(comp_vals):.1f}" if comp_vals else "\u2014"

        use_vals = [
            q["annotation"]["usefulness"]
            for q in queries
            if q["annotation"]["usefulness"] is not None
        ]
        avg_use = f"{sum(use_vals) / len(use_vals):.1f}" if use_vals else "\u2014"

        col1, col2, col3, col4, col5, col6, col7 = st.columns(7)
        col1.metric("Total", s["total"])
        col2.metric("Completed", s["completed"])
        col3.metric("Errors", s["errors"])
        col4.metric("Annotated", annotated)
        col5.metric("Grounded %", grounded_pct)
        col6.metric("Avg completeness", avg_comp)
        col7.metric("Avg usefulness", avg_use)

        st.markdown("#### Per-Query Results")
        for q in queries:
            label = f"{q['id']} \u2014 {q['category']}"
            with st.expander(label):
                st.markdown(f"**Query:** {q['query']}")
                expected = ", ".join(q["expected_source_ids"])
                st.markdown(f"**Expected sources:** `{expected}`")

                if q["error"]:
                    st.error(q["error"])
                else:
                    st.markdown("**Answer:**")
                    st.markdown(q["answer"])
                    if q["source_count"] > 0:
                        sources_df = pd.DataFrame(
                            sorted(q["sources"], key=lambda x: x["rank"])
                        )
                        st.markdown("**Sources:**")
                        st.dataframe(
                            sources_df[["rank", "title", "url", "chunk_id"]],
                            width="stretch",
                        )

                ann = q["annotation"]
                st.markdown("**Annotations:**")
                grounded_text = (
                    "Yes" if ann["grounded"] is True
                    else ("No" if ann["grounded"] is False else "\u2014")
                )
                st.markdown(f"- Grounded: {grounded_text}")
                comp_text = (
                    f"{ann['completeness']}/5"
                    if ann["completeness"] is not None
                    else "\u2014"
                )
                st.markdown(f"- Completeness: {comp_text}")
                use_text = (
                    f"{ann['usefulness']}/5"
                    if ann["usefulness"] is not None
                    else "\u2014"
                )
                st.markdown(f"- Usefulness: {use_text}")
                if ann["notes"]:
                    st.markdown(f"- Notes: {ann['notes']}")
