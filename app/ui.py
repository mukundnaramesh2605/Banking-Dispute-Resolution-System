"""Shared helpers for every Streamlit page: setup, disclaimer, cached resources, trace view."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402

DECISION_STYLE = {
    "approve": ("✅", "green"), "need_info": ("📝", "orange"), "escalate": ("🧑‍💼", "violet"),
    "reject": ("⛔", "red"), None: ("⏳", "gray"),
}
LABEL = {"approve": "Approved", "need_info": "More info needed", "escalate": "Sent to human review",
         "reject": "Rejected after review", None: "Waiting"}


def setup(title: str, icon: str = "🏦"):
    st.set_page_config(page_title=f"DisputeDesk · {title}", page_icon=icon, layout="wide")
    st.warning(f"**Educational project.** {config.DISCLAIMER}", icon="⚠️")
    if getattr(config, "FAKE_LLM", False):
        st.info("🧪 Test mode: agents run offline with rules and templates (no API calls).")
    key_sidebar()


# ---------------- the user's own Groq key ----------------
def _save_key():
    st.session_state["groq_key"] = st.session_state.get("groq_key_input", "").strip()
    st.session_state.pop("groq_key_status", None)


def _clear_key():
    st.session_state["groq_key"] = ""
    st.session_state["groq_key_input"] = ""
    st.session_state.pop("groq_key_status", None)


def key_sidebar():
    """Password box in the sidebar. The key lives only in this browser tab's session:
    refreshing or closing the tab clears it. It is never written to disk or the audit log."""
    with st.sidebar:
        st.markdown("#### 🔑 Your Groq API key")
        if "groq_key_input" not in st.session_state:  # keep the box filled when moving between pages
            st.session_state["groq_key_input"] = st.session_state.get("groq_key", "")
        st.text_input("Groq API key", type="password", key="groq_key_input", on_change=_save_key,
                      placeholder="gsk_...", label_visibility="collapsed", autocomplete="off")
        st.caption("Used only for your requests and only in this tab. Cleared when you refresh or close it. "
                   "Get a free key at [console.groq.com](https://console.groq.com/keys).")
        if st.session_state.get("groq_key"):
            if st.button("Check key", width="stretch"):
                from src.llm import check_key
                st.session_state["groq_key_status"] = check_key(st.session_state["groq_key"])
            ok_msg = st.session_state.get("groq_key_status")
            if ok_msg:
                (st.success if ok_msg[0] else st.error)(ok_msg[1])
            st.button("Clear key", width="stretch", on_click=_clear_key)
        elif getattr(config, "APP_USES_SERVER_KEY", False) and config.GROQ_API_KEY:
            st.caption("No key entered: using the server's key from .env (development mode).")


def api_key() -> str | None:
    """The key to use for this request, or None if the agents cannot call Groq."""
    if getattr(config, "FAKE_LLM", False):
        return None
    if st.session_state.get("groq_key"):
        return st.session_state["groq_key"]
    if getattr(config, "APP_USES_SERVER_KEY", False) and config.GROQ_API_KEY:
        return config.GROQ_API_KEY
    return None


def key_ready() -> bool:
    return bool(getattr(config, "FAKE_LLM", False) or api_key())


def require_key_message():
    st.info("🔑 Enter your own Groq API key in the sidebar to run the agents. It stays in this browser tab only.")


@st.cache_resource(show_spinner="Loading the policy index and the agent graph (first time only)...")
def resources():
    """Load the saved Chroma index, the DB connection and the compiled graph ONCE per app start."""
    from src.graph import get_app
    from src.tools import _conn

    _conn()
    if getattr(config, "FAKE_LLM", False):
        from src import fakes
        fakes.install()
    else:
        try:
            from src.rag import get_retriever
            get_retriever()
        except Exception as e:  # e.g. embedding model not downloaded yet: agents fall back, nothing crashes
            st.warning(f"Policy search index could not be loaded ({str(e)[:120]}). Run `python -m src.rag` once. "
                       "Cases still run; the Policy Agent will report the problem in the trace.")
    return get_app()


@st.cache_data(ttl=600)
def customers() -> pd.DataFrame:
    from src.tools import _rows
    return pd.DataFrame(_rows("SELECT customer_id, name, city FROM customers ORDER BY customer_id"))


def decision_badge(decision, prefix=""):
    icon, color = DECISION_STYLE.get(decision, DECISION_STYLE[None])
    st.markdown(f"### {prefix}:{color}[{icon} {LABEL.get(decision, decision)}]")


def _facts(state):
    return ((state.get("investigation") or {}).get("facts")) or {}


def render_trace(state: dict, expanded: bool = False):
    """Step-by-step view of what each agent did (Agent Trace and Audit Log pages)."""
    if not state:
        st.info("No trace available.")
        return
    route = [n for n in state.get("route_log", []) if n != "supervisor"]
    st.markdown("**Agent order:** " + "  →  ".join(f"`{n}`" for n in route))
    if state.get("errors"):
        with st.expander(f"⚠️ {len(state['errors'])} handled error(s)"):
            for e in state["errors"]:
                st.code(e, language=None)

    # 1. Guard
    g = state.get("guard") or {}
    with st.expander(f"1 · Input Guard: {'FLAGGED' if g.get('flagged') else 'passed'}", expanded=expanded):
        st.write({"flagged": g.get("flagged"), "prompt_guard_score": g.get("score"),
                  "phrase_rules_hit": len(g.get("rule_hits", [])), "source": g.get("source")})
        if g.get("reason"):
            st.warning(g["reason"])

    # 2. Supervisor
    c = state.get("classification") or {}
    with st.expander(f"2 · Supervisor: category **{c.get('category')}**", expanded=expanded):
        st.write(c)
        if state.get("memory"):
            st.caption("Earlier DisputeDesk cases from this customer (long-term memory):")
            st.dataframe(pd.DataFrame(state["memory"]), hide_index=True, width="stretch")

    # 3. Vision
    v = state.get("vision")
    if v is not None:
        with st.expander("3 · Vision Agent: " + ("read the image" if v.get("ok") else "could not read the image"),
                         expanded=expanded):
            cols = st.columns([1, 2])
            p = state.get("image_path")
            if p and Path(p).exists():
                try:
                    cols[0].image(p, width="stretch")
                except Exception:
                    cols[0].caption(f"Image file could not be shown: {state.get('image_name')}")
            if v.get("ok"):
                d = v["details"]
                cols[1].table(pd.DataFrame({"field": ["merchant", "amount", "date", "txn_id", "image_type", "readable"],
                                            "value": [("not found" if d.get(k) is None else str(d.get(k)))
                                                      for k in ["merchant", "amount", "date", "txn_id", "image_type", "readable"]]}))
            else:
                cols[1].error(v.get("error"))

    # 4. Investigator
    inv = state.get("investigation")
    if inv is not None:
        f = inv.get("facts") or {}
        calls = inv.get("tool_calls", [])
        with st.expander(f"4 · Investigator: {len(calls)} tool call(s), transaction "
                         f"**{(f.get('txn') or {}).get('txn_id', 'not identified')}**", expanded=expanded):
            if calls:
                st.dataframe(pd.DataFrame([{"#": i + 1, "tool": x["tool"], "chosen by": x.get("by", "llm"),
                                            "arguments": str(x["args"]), "result": str(x["result"])[:160]}
                                           for i, x in enumerate(calls)]), hide_index=True, width="stretch")
                st.caption("chosen by **llm** = the agent picked this tool; **auto** = safety-net lookup the rules needed")
            st.markdown(f"**How the transaction was found:** {f.get('identify_note') or '-'}")
            if f.get("txn"):
                st.dataframe(pd.DataFrame([f["txn"]]), hide_index=True, width="stretch")
            for e in f.get("evidence", []):
                st.markdown(f"- {e}")
            if inv.get("llm_summary"):
                st.caption(f"Agent summary: {inv['llm_summary']}")

    # 5. Policy
    pol = state.get("policy")
    if pol is not None:
        with st.expander(f"5 · Policy Agent: {'covered' if pol.get('covered') else 'NOT covered'} · "
                         f"{len(pol.get('attempts', []))} search(es) · {', '.join(pol.get('sources', [])) or 'no source'}",
                         expanded=expanded):
            if pol.get("attempts"):
                st.markdown("**Search attempts** (the agent checks each result and rewrites the query if it is weak):")
                st.dataframe(pd.DataFrame(pol["attempts"]), hide_index=True, width="stretch")
            if pol.get("answer"):
                st.info(pol["answer"])
            for ch in pol.get("chunks", []):
                with st.expander(f"📄 {ch['file']} · {ch.get('rules') or 'intro'}"
                                 + (f" · similarity {ch['score']}" if ch.get("score") is not None else "")):
                    st.text(ch["text"])

    # 6. Risk
    r = state.get("risk")
    if r is not None:
        with st.expander(f"6 · Risk Agent: **{r['decision']}** (confidence {r['confidence']})", expanded=True):
            a, b, c3 = st.columns(3)
            a.metric("LLM proposed", r.get("llm_decision") or "-")
            b.metric("Final (after policy rules)", r["decision"])
            c3.metric("Priority", r.get("priority", "normal"))
            st.markdown(f"**Reason:** {r['reason']}")
            st.markdown("**Policy files:** " + (", ".join(f"`{x}`" for x in r.get("policy_files", [])) or "-"))
            if r.get("rules_fired"):
                st.markdown("**Policy rules that fired** (plain Python guardrails, the LLM cannot override these):")
                st.dataframe(pd.DataFrame(r["rules_fired"]), hide_index=True, width="stretch")
            if r.get("llm_reason") and r.get("llm_reason") != r["reason"]:
                st.caption(f"LLM's own reasoning: {r['llm_reason']}")
            if r.get("missing_info"):
                st.markdown("**Asked the customer for:** " + "; ".join(r["missing_info"]))

    # 7. Human review
    hr = state.get("human_review")
    if hr:
        with st.expander(f"7 · Human review: **{hr['action']}** by {hr.get('reviewer')}", expanded=expanded):
            st.write(hr)

    # 8. Reply
    rep = state.get("reply")
    if rep:
        with st.expander(f"8 · Reply Agent ({rep.get('source')})", expanded=expanded):
            st.markdown(rep["text"])
            if rep.get("note"):
                st.caption(rep["note"])
