import streamlit as st

import ui
from src import audit

ui.setup("Audit Log", "📒")
st.title("📒 Audit Log")
st.caption("Every case is saved: complaint, image details, agent order, tool calls, sources, decision, reason, "
           "reviewer choice and reply.")

all_cases = audit.list_cases()
if all_cases.empty:
    st.info("No cases yet.")
    st.stop()

c1, c2, c3 = st.columns(3)
cat = c1.selectbox("Category", ["All"] + sorted(all_cases.category.dropna().unique()))
dec = c2.selectbox("Final decision", ["All"] + sorted(all_cases.final_decision.dropna().unique()))
status = c3.selectbox("Status", ["All", "closed", "waiting_human"])
df = audit.list_cases(category=None if cat == "All" else cat, decision=None if dec == "All" else dec,
                      status=None if status == "All" else status)

m = st.columns(4)
m[0].metric("Cases", len(df))
m[1].metric("Approved", int((df.final_decision == "approve").sum()))
m[2].metric("Need info", int((df.final_decision == "need_info").sum()))
m[3].metric("Escalated / reviewed", int(df.reviewer_action.notna().sum() + (df.status == "waiting_human").sum()))

cols = ["case_id", "created_at", "customer_id", "category", "txn_id", "agent_decision", "final_decision",
        "confidence", "priority", "rules_fired", "policy_files", "status", "reviewer", "reviewer_action", "tool_calls"]
st.dataframe(df[cols], hide_index=True, width="stretch")
st.download_button("Download as CSV", df.drop(columns=["trace_json"]).to_csv(index=False),
                   file_name="disputedesk_audit_log.csv", mime="text/csv")

st.divider()
st.subheader("Open the full trace of one case")
if not df.empty:
    case_id = st.selectbox("Case", list(df.case_id))
    case = audit.get_case(case_id)
    st.markdown(f"> {case['message']}")
    if case.get("reviewer"):
        st.markdown(f"**Reviewed by** {case['reviewer']} on {case['reviewed_at']}: **{case['reviewer_action']}** "
                    f"{('· ' + case['reviewer_note']) if case.get('reviewer_note') else ''}")
    ui.render_trace(case["trace"])
