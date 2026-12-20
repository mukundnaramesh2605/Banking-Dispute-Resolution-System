import uuid

import pandas as pd
import streamlit as st

import ui
from src import config
from src.graph import start_case
from src.vision import ALLOWED_TYPES, validate_image

ui.setup("Submit a Dispute", "📨")
st.title("📨 Submit a Dispute")
app = ui.resources()

# ---- optional: fill the form from a labelled test complaint (handy for demos) ----
tc = pd.read_csv(config.TEST_COMPLAINTS) if config.TEST_COMPLAINTS.exists() else None
if tc is not None:
    with st.expander("Try a sample complaint from the test set"):
        pick = st.selectbox("Sample", ["-"] + [f"{r.complaint_id} · {r.message[:70]}" for r in tc.itertuples()])
        if pick != "-" and st.button("Use this sample"):
            row = tc[tc.complaint_id == pick.split(" · ")[0]].iloc[0]
            st.session_state.update(customer=row.customer_id, message=row.message,
                                    sample_image=row.image_file if isinstance(row.image_file, str) else None)
            st.rerun()

cust = ui.customers()
options = list(cust.customer_id)
default = options.index(st.session_state["customer"]) if st.session_state.get("customer") in options else 0
customer = st.selectbox("Customer", options, index=default,
                        format_func=lambda c: f"{c} · {cust.set_index('customer_id').loc[c, 'name']} ({cust.set_index('customer_id').loc[c, 'city']})")
message = st.text_area("Complaint", value=st.session_state.get("message", ""), height=110,
                       placeholder="e.g. I was charged twice by Swiggy on 18 Nov for Rs. 1,240")
upload = st.file_uploader("Proof image (optional): SMS alert, payment screenshot or receipt",
                          type=[e.strip(".") for e in ALLOWED_TYPES])
sample_img = st.session_state.get("sample_image")
if sample_img and not upload:
    st.caption(f"Sample image attached: `{sample_img}`")
    if st.button("Remove sample image"):
        st.session_state["sample_image"] = None
        st.rerun()

if not ui.key_ready():
    ui.require_key_message()
if st.button("Submit dispute", type="primary", disabled=not ui.key_ready()):
    if not message.strip():
        st.error("Please describe the problem before submitting.")
        st.stop()
    image_path, image_name = None, None
    if upload is not None:
        data = upload.getvalue()
        err = validate_image(data, upload.name)
        if err:
            st.error(err)
            st.stop()
        up_dir = config.ARTIFACTS / "uploads"
        up_dir.mkdir(exist_ok=True)
        image_path = str(up_dir / f"{uuid.uuid4().hex[:10]}{'.' + upload.name.rsplit('.', 1)[-1].lower()}")
        open(image_path, "wb").write(data)
        image_name = upload.name
    elif sample_img:
        image_path, image_name = str(config.IMAGE_DIR / sample_img), sample_img

    with st.spinner("The agents are working on the case (guard → supervisor → vision → investigator → policy → risk → reply)..."):
        try:
            from src.llm import use_api_key
            with use_api_key(ui.api_key()):  # this tab's key, for this request only
                res = start_case(customer, message, image_path=image_path, image_name=image_name, app=app)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()
    st.session_state["last_case"] = res["case_id"]
    st.session_state["last_result"] = res
    for k in ("message", "sample_image"):
        st.session_state.pop(k, None)

res = st.session_state.get("last_result")
if res:
    s = res["state"]
    st.divider()
    st.caption(f"Case `{res['case_id']}`")
    final = s.get("final_decision") if res["status"] == "closed" else "escalate"
    ui.decision_badge(final)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Details read from the image**")
        v = s.get("vision")
        if v is None:
            st.caption("No image attached (Vision Agent skipped).")
        elif v.get("ok"):
            st.table(pd.DataFrame([{k: ("not found" if v["details"].get(k) is None else v["details"].get(k))
                                    for k in ("merchant", "amount", "date", "txn_id")}]))
        else:
            st.error(v.get("error"))
        st.markdown("**Extracted details**")
        f = ui._facts(s)
        t = f.get("txn") or {}
        st.table(pd.DataFrame([{"category": (s.get("classification") or {}).get("category"),
                                "transaction": t.get("txn_id", "not identified"), "merchant": t.get("merchant", "-"),
                                "amount": t.get("amount", "-"), "date": t.get("date", "-")}]))
    with c2:
        r = s.get("risk") or {}
        st.markdown("**Decision**")
        st.metric("Confidence", r.get("confidence"))
        st.markdown(r.get("reason", ""))
        st.markdown("**Sources:** " + ", ".join(f"`{x}`" for x in r.get("policy_files", [])))

    st.markdown("**Reply to the customer**")
    if res["status"] == "waiting_human":
        st.info("This case was sent to the **Human Review Queue**. The customer gets this holding message now; "
                "the final reply is written after the reviewer decides.")
        st.markdown("> Thank you for contacting us. Your case has been passed to our specialist team for review. "
                    "You will hear from us within 2 working days.")
    else:
        st.markdown("> " + (s.get("reply") or {}).get("text", "").replace("\n", "\n> "))
    try:
        st.page_link("pages/2_Agent_Trace.py", label="See what each agent did →", icon="🔎")
    except Exception:
        st.caption("Open **Agent Trace** in the sidebar to see what each agent did.")
