import streamlit as st

from src.bm25_retrieve import load_chunks, build_index
from src.config import DATA_PROCESSED_DIR
from src.rag_answer import answer_question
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


tab_analytics, tab_copilot, tab_memo, tab_eval = st.tabs(
    ["Analytics", "Ask Copilot", "Risk Memo", "Eval"]
)

with tab_analytics:
    st.header("Complaint Analytics")
    st.info("Analytics dashboard will appear here.")

with tab_copilot:
    st.header("Задайте вопрос по материалам Банка России")

    question = st.text_area(
        "Ваш вопрос:",
        height=100,
        placeholder="Введите вопрос ...",
    )

    col1, col2 = st.columns(2)
    with col1:
        top_k = st.slider("top_k", 1, 10, 5)
    with col2:
        candidate_k = st.slider("candidate_k", 5, 50, 20)

    show_context = st.checkbox("Показать контекст", value=False)

    if st.button("Спросить", type="primary"):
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
    st.header("Risk Memo")
    st.info("Risk memo generation with sources will appear here.")

with tab_eval:
    st.header("Evaluation")
    st.info("Evaluation page will appear here.")
