"""DisputeDesk Streamlit app. Run from the project root:  streamlit run app/Home.py"""
import ui  # noqa: F401  (sets up the import path)
import streamlit as st

from src import audit, config

ui.setup("Home")
st.title("🏦 DisputeDesk")
st.markdown("#### Multi-agent, multimodal card dispute resolution with LangGraph, tool calling and agentic RAG")
st.markdown(
    "A customer types a complaint like *\"I was charged twice\"* and can attach a payment screenshot, SMS alert "
    "or receipt. A **supervisor agent** hands the case to small specialist agents one step at a time. Every "
    "decision follows the written policy, cites its source file, and risky cases wait for a **human reviewer**."
)

df = audit.list_cases()
c = st.columns(4)
c[0].metric("Cases handled", len(df))
c[1].metric("Resolved automatically", f"{(df.final_decision.isin(['approve', 'need_info']) & df.reviewer_action.isna()).mean():.0%}" if len(df) else "-")
c[2].metric("Waiting for a human", int((df.status == "waiting_human").sum()) if len(df) else 0)
c[3].metric("Average confidence", f"{df.confidence.mean():.2f}" if len(df) and df.confidence.notna().any() else "-")

st.subheader("How a case flows")
st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2ff", fontname="Helvetica", fontsize=11];
  edge [fontname="Helvetica", fontsize=9, color="#64748b"];
  in [label="Complaint\\n+ optional image", fillcolor="#f1f5f9"];
  guard [label="Input Guard\\nprompt-injection check"];
  sup [label="Supervisor\\ncategory + routing", fillcolor="#c7d2fe"];
  vis [label="Vision Agent\\nreads proof image"];
  inv [label="Investigator\\ncalls bank tools"];
  pol [label="Policy Agent\\nagentic RAG"];
  risk [label="Risk Agent\\nLLM + policy rules"];
  hum [label="Human review\\n(pause)", fillcolor="#fde68a"];
  rep [label="Reply Agent"];
  out [label="Reply + audit log", fillcolor="#f1f5f9"];
  in -> guard -> sup;
  sup -> vis [label="image attached"]; vis -> sup;
  sup -> inv; inv -> sup;
  sup -> pol [label="transaction found"]; pol -> sup;
  sup -> risk; risk -> sup;
  sup -> hum [label="escalate"]; hum -> sup;
  sup -> rep -> out;
}""")

st.subheader("The agent team")
st.dataframe([
    {"Agent": "Input Guard", "Job": "Flag attempts to override the agents' rules", "Tools / model": "Llama Prompt Guard 2 + phrase rules"},
    {"Agent": "Supervisor", "Job": "Find the category and pick the next agent", "Tools / model": f"{config.CLASSIFIER_MODEL}, LangGraph conditional edges"},
    {"Agent": "Vision", "Job": "Read merchant, amount, date, txn ID from the image; 'not found' if unreadable", "Tools / model": f"{config.VISION_MODEL}, Pydantic"},
    {"Agent": "Investigator", "Job": "Find the transaction and collect evidence", "Tools / model": f"{config.INVESTIGATOR_MODEL} + 5 bank tools"},
    {"Agent": "Policy", "Job": "Find the rule; retry if weak; say when not covered", "Tools / model": "Chroma + MiniLM, LLM grader"},
    {"Agent": "Risk", "Job": "Decide approve / need info / escalate with confidence and sources", "Tools / model": f"{config.RISK_MODEL} + 19 rule checks in Python"},
    {"Agent": "Reply", "Job": "Polite reply, never promises a refund that is not allowed", "Tools / model": f"{config.REPLY_MODEL} + safety check"},
], hide_index=True, width="stretch")

st.caption("Use the pages on the left: Submit a Dispute → Agent Trace → Human Review Queue → Audit Log.")
