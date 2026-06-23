import streamlit as st

st.set_page_config(page_title="FinReg Copilot", layout="wide")
st.title("FinReg Copilot")

tab_analytics, tab_copilot, tab_memo, tab_eval = st.tabs(
    ["Analytics", "Ask Copilot", "Risk Memo", "Eval"]
)

with tab_analytics:
    st.header("Complaint Analytics")
    st.info("Analytics dashboard will appear here.")

with tab_copilot:
    st.header("Ask Copilot")
    st.info("RAG search over regulatory materials will appear here.")

with tab_memo:
    st.header("Risk Memo")
    st.info("Risk memo generation with sources will appear here.")

with tab_eval:
    st.header("Evaluation")
    st.info("Evaluation page will appear here.")
