"""Ask — question in plain words -> an AI answer written ONLY from real customer reviews, with citations,
checked quotes and the evidence underneath. Without an API key it shows the matching evidence instead."""

import pandas as pd
import streamlit as st

from lib import data, llm, ui

D = data.load()
m, cl, rt = D["m"], D["cl"], D["rt"]
f = data.filtered(m)
ids = set(f.record_id)
AI = llm.client() is not None

ui.page_title("Ask", "Ask anything about what Urban Company customers say. "
              + (f"An AI ({llm.label()}) writes the answer using <b>only</b> matching customer reviews — every point is cited "
                 "to real reviews and every quote is checked." if AI else
                 "The answer is the matching customer sentences, grouped by theme. (AI-written answers are off: no "
                 "API key is set.)"))

EXAMPLES = ["How do customers describe why they did or did not book again?",
            "What do customers expect once a booking is complete?", "Why do customers switch to local providers or other apps?",
            "What frustrates customers about refunds and charges?", "What do happy customers praise most?",
            "What new services or features do customers ask for?"]
st.html("<div style='font-size:.8rem;color:#8a8a8a;margin:.2rem 0'>Try one of these:</div>")
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 3].button(ex, key=f"ex{i}", width="stretch"):
        st.session_state["ask_q"] = ex

EV = data.ROOT / "evals"
if (EV / "ask_eval_summary.csv").exists():
    with st.expander("📏 How well does Ask work? — evaluation on 25 test questions (retrieval)"):
        summ = data.read(EV / "ask_eval_summary.csv")
        mine = summ.iloc[1] if data.search_model()[0] is None else summ.iloc[0]
        ui.stat_row([(f"{mine.avg_relevance_at_5_pct:.0f}%", f"of top-5 retrieved sentences relevant ({mine['mode']})"),
                     (f"{mine.faithful_quotes_pct:.0f}%", "of quoted sentences found word for word in the original review"),
                     (f"{mine.questions_fully_relevant_5_of_5}/23", "questions with all 5 retrieved sentences relevant"),
                     (str(mine.cannot_answer_guardrail), "'cannot answer from reviews' questions handled")])
        ui.note("This measured the search step (before AI answers were added). AI answers now also rewrite each question "
                "into customer-style search phrases, which fixes the weakest cases found here (broad 'why' questions, "
                "brand names, filler words like 'describe').")
        st.dataframe(data.read(EV / "ask_eval_results.csv")[["qid", "question", "type", "mode", "relevance_at_5", "verdicts", "note"]],
                     width="stretch", hide_index=True,
                     column_config={"relevance_at_5": st.column_config.ProgressColumn("Relevance@5", min_value=0,
                                                                                      max_value=100, format="%d%%")})

st.session_state.setdefault("history", [])
st.session_state.setdefault("ai_used", 0)
typed = st.chat_input("Ask about Urban Company customers…")
q = typed or st.session_state.pop("ask_q", None)


def evidence_table(ev: pd.DataFrame, cited=None):
    show = ev if not cited else ev[ev.eid.isin(cited)]
    out = show.assign(source_file_row=show.original_file.astype(str) + " : " + show.original_row.astype("Int64").astype(str))
    st.dataframe(out[["eid", "sentence", "rating", "source", "theme", "record_id", "source_file_row", "full_text"]],
                 width="stretch", hide_index=True,
                 column_config={"eid": "Ref", "sentence": st.column_config.TextColumn("Customer sentence", width="large"),
                                "full_text": st.column_config.TextColumn("Full original review", width="large"),
                                "source_file_row": "Original file : row"})


def show_checks(a):
    c = a["check"]
    if c["unverified"]:
        st.warning(f"⚠︎ {len(c['unverified'])} quoted phrase(s) could not be found word for word in the evidence — treat "
                   f"them with care: " + "; ".join(f"“{x[:80]}”" for x in c["unverified"]))
    else:
        st.html(f"<div style='font-size:.8rem;color:#009E73'>✓ All {c['quotes']} quotes checked word for word against "
                f"the customer reviews · {len(c['cited'])} reviews cited · written by AI from "
                f"{a['ev'].record_id.nunique()} retrieved reviews</div>")
    with st.expander(f"Evidence behind this answer — {len(c['cited'])} cited sentences"):
        evidence_table(a["ev"], c["cited"] or None)
    with st.expander("How this answer was made"):
        st.markdown("1. The question was turned into these customer-style search phrases: "
                    + " · ".join(f"*{p}*" for p in a["phrases"]))
        st.markdown(f"2. The engine retrieved {len(a['ev'])} matching sentences from {a['ev'].record_id.nunique()} "
                    f"reviews ({'meaning-based' if a['method'] == 'meaning' else 'keyword'} search, current filters).")
        st.markdown(f"3. Theme counts were computed by code over the whole dataset; {llm.label()} wrote the answer "
                    "using only those sentences and counts, citing each point.")
        st.markdown("4. Code checked every quote against the reviews.")
        evidence_table(a["ev"])


def evidence_only(a):
    res = a["res"]
    if res.empty:
        st.write("No customer sentences match this. Try different words (e.g. “refund”, “late”, “AC damaged”).")
        return
    bt = res[res.theme != "Unassigned"].groupby("theme").record_id.nunique().sort_values(ascending=False)
    st.html(f"<div style='font-size:1rem;margin-bottom:.4rem'>Found <b>{res.record_id.nunique()}</b> matching customer "
            f"sentences" + (f", most often about <b>{ui.esc(bt.index[0])}</b>" if len(bt) else "") + ".</div>")
    ui.quotes([(r.sentence, data.cite(r._asdict())) for r in res.head(8).itertuples()], 8)


def run_ai(question: str):
    with st.status("Reading the customer reviews…", expanded=False) as s:
        s.update(label="Turning your question into search phrases…")
        phrases = llm.expand(question)
        s.update(label="Finding matching customer sentences…")
        ev, stats = llm.gather(question, phrases, cl, m, rt, ids)
        s.update(label=f"Found {len(ev)} sentences from {ev.record_id.nunique() if len(ev) else 0} reviews", state="complete")
    if ev.empty:
        st.write("No customer reviews match this question. Try different words.")
        return None
    text = st.write_stream(llm.stream_answer(question, ev, stats))
    a = {"q": question, "mode": "ai", "text": text, "ev": ev, "phrases": phrases,
         "method": "meaning" if data.search_model()[0] is not None else "keywords", "check": llm.check(text, ev),
         "cannot": data.cannot_answer(question)}
    show_checks(a)
    return a


if q:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant", avatar="🔎"):
        if data.cannot_answer(q):
            st.warning(data.cannot_answer(q))
        if AI and st.session_state["ai_used"] < llm.MAX_AI_ANSWERS_PER_SESSION:
            try:
                a = run_ai(q)
                st.session_state["ai_used"] += 1
            except Exception as exc:  # API problem -> fall back to evidence
                code = getattr(getattr(exc, "response", None), "status_code", None)
                why = {429: "the AI provider's rate limit or plan quota was reached",
                       401: "the API key was not accepted", 403: "the API key has no access to this model"}.get(
                    code, type(exc).__name__)
                st.info(f"AI answer unavailable right now ({why}); showing the matching evidence instead.")
                res, _ = data.search(q, cl, ids, k=40)
                a = {"q": q, "mode": "evidence", "res": res.merge(m[["record_id", "rating", "source"]], on="record_id")}
                evidence_only(a)
        else:
            if AI:
                st.info(f"This session has used its {llm.MAX_AI_ANSWERS_PER_SESSION} AI answers; showing evidence instead.")
            res, _ = data.search(q, cl, ids, k=40)
            a = {"q": q, "mode": "evidence", "res": res.merge(m[["record_id", "rating", "source"]], on="record_id")}
            evidence_only(a)
    if a:
        st.session_state["history"].insert(0, a)
    past = st.session_state["history"][1:5]
else:
    past = st.session_state["history"][:5]

for a in past:
    with st.chat_message("user"):
        st.write(a["q"])
    with st.chat_message("assistant", avatar="🔎"):
        if a.get("cannot"):
            st.warning(a["cannot"])
        if a["mode"] == "ai":
            st.markdown(a["text"])
            show_checks(a)
        else:
            evidence_only(a)

if AI:
    st.caption(f"AI answers this session: {st.session_state['ai_used']}/{llm.MAX_AI_ANSWERS_PER_SESSION}. "
               f"Answers are written by {llm.label()} from the evidence shown; check the cited reviews before relying on them.")
