import pandas as pd
import streamlit as st

import ui
from src import audit
from src.graph import resume_case

ui.setup("Human Review Queue", "🧑‍💼")
st.title("🧑‍💼 Human Review Queue")
st.caption("Risky cases wait here. Read the evidence and choose approve, reject or ask for more information. "
           "Your choice is saved, the paused agents continue, and the reply is written for your decision.")
app = ui.resources()

reviewer = st.text_input("Your name (saved in the audit log)", value=st.session_state.get("reviewer", ""))
st.session_state["reviewer"] = reviewer

if msg := st.session_state.pop("review_done", None):
    st.success(msg)

queue = audit.pending_reviews()
if queue.empty:
    st.info("No cases are waiting for review. 🎉")
    st.stop()

queue = queue.sort_values(["priority", "created_at"], ascending=[True, True])  # "high" sorts before "normal"
st.markdown(f"**{len(queue)} case(s) waiting**")

for row in queue.itertuples():
    case = audit.get_case(row.case_id)
    s = case["trace"]
    f = ui._facts(s)
    t = f.get("txn") or {}
    flag = "🔴 HIGH PRIORITY · " if row.priority == "high" else ""
    with st.expander(f"{flag}{row.case_id} · {row.customer_id} · {row.category} · "
                     f"Rs. {t.get('amount', '-')} {t.get('merchant', '')}", expanded=len(queue) <= 3):
        st.markdown(f"> {row.message}")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Why it was escalated**")
            st.write(row.reason)
            rules = (s.get("risk") or {}).get("rules_fired", [])
            if rules:
                st.dataframe(pd.DataFrame(rules)[["rule", "file", "note"]], hide_index=True, width="stretch")
        with c2:
            st.markdown("**Evidence**")
            if t:
                st.write({k: t[k] for k in ("txn_id", "merchant", "amount", "date", "country", "card_present")})
            for e in f.get("evidence", []):
                st.markdown(f"- {e}")
            p = s.get("image_path")
            if p:
                try:
                    st.image(p, width=260)
                except Exception:
                    st.caption(f"Image: {s.get('image_name')}")

        note = st.text_input("Note for the audit log (optional). For Ask for more info, the customer is asked for this.", key=f"note_{row.case_id}")
        b1, b2, b3 = st.columns(3)
        action = None
        if b1.button("✅ Approve", key=f"a_{row.case_id}", width="stretch"):
            action = "approve"
        if b2.button("⛔ Reject", key=f"r_{row.case_id}", width="stretch"):
            action = "reject"
        if b3.button("📝 Ask for more info", key=f"n_{row.case_id}", width="stretch"):
            action = "need_info"
        if action:
            if not ui.key_ready():
                st.error("Enter your Groq API key in the sidebar first (it is used to write the reply).")
            elif not reviewer.strip():
                st.error("Please enter your name first.")
            else:
                with st.spinner("Saving your decision and writing the reply..."):
                    try:
                        from src.llm import use_api_key
                        with use_api_key(ui.api_key()):
                            res = resume_case(row.case_id, action, reviewer=reviewer.strip(), note=note, app=app)
                        st.session_state["review_done"] = (f"{row.case_id}: {action} saved. Reply sent:\n\n"
                                                           + (res['state'].get('reply') or {}).get('text', ''))
                    except Exception as e:
                        st.session_state["review_done"] = f"Could not save the review: {e}"
                st.rerun()
