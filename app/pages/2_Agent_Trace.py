import streamlit as st

import ui
from src import audit

ui.setup("Agent Trace", "🔎")
st.title("🔎 Agent Trace")
st.caption("What each agent did, in order: image details, tool calls and results, policy chunks with file names, "
           "and the decision with confidence and reason.")

df = audit.list_cases()
if df.empty:
    st.info("No cases yet. Submit one on the **Submit a Dispute** page.")
    st.stop()

ids = list(df.case_id)
last = st.session_state.get("last_case")
case_id = st.selectbox("Case", ids, index=ids.index(last) if last in ids else 0,
                       format_func=lambda c: f"{c} · {df.set_index('case_id').loc[c, 'customer_id']} · "
                                             f"{df.set_index('case_id').loc[c, 'category']} · "
                                             f"{df.set_index('case_id').loc[c, 'final_decision']}")
case = audit.get_case(case_id)
st.markdown(f"**Customer:** {case['customer_id']}  ·  **Status:** {case['status']}")
st.markdown(f"> {case['message']}")
ui.render_trace(case["trace"])
