"""Ask — type a question in plain words; the engine answers with what customers actually wrote,
grouped by theme. It never writes its own answer text, so every line is real customer evidence."""

import pandas as pd
import streamlit as st

from lib import data, ui

D = data.load()
m, cl, rt = D["m"], D["cl"], D["rt"]
f = data.filtered(m)
ids = set(f.record_id)

ui.page_title("Ask", "Ask a question in plain words. The answer is built only from what customers wrote — the matching "
              "sentences, grouped by theme, with how many reviews say something similar. Nothing is invented.")

EXAMPLES = ["What do customers expect once a booking is complete?", "Why do customers say they won't book again?",
            "refund not received", "professional did not come and nobody informed me",
            "local technician is cheaper", "please add more services"]
st.html("<div style='font-size:.8rem;color:#8a8a8a;margin:.2rem 0'>Try one of these:</div>")
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 3].button(ex, key=f"ex{i}", width="stretch"):
        st.session_state["ask_q"] = ex

EV = data.ROOT / "evals"
if (EV / "ask_eval_summary.csv").exists():
    with st.expander("📏 How well does Ask work? — evaluation on 25 test questions"):
        summ = data.read(EV / "ask_eval_summary.csv")
        online = data.search_model()[0] is None
        mine = summ.iloc[1] if online else summ.iloc[0]
        ui.stat_row([(f"{mine.avg_relevance_at_5_pct:.0f}%", f"of top-5 answers relevant ({mine['mode']})"),
                     (f"{mine.faithful_quotes_pct:.0f}%", "of quoted sentences found word for word in the original review"),
                     (f"{mine.questions_fully_relevant_5_of_5}/23", "questions with all 5 answers relevant"),
                     (str(mine.cannot_answer_guardrail), "‘cannot answer from reviews’ questions handled")])
        ui.note(f"You are using <b>{mine['mode']}</b>. It is weakest on: {mine.weak_on}. "
                "Relevance was judged by an AI judge (Claude) reading every top-5 answer; quotes and the guardrail were "
                "checked automatically.")
        bt = data.read(EV / "ask_eval_by_type.csv").set_index("type")
        st.dataframe(bt.rename(columns={"keywords": "Keyword search (online) %", "meaning": "Meaning search (laptop) %"}),
                     width="stretch")
        res = data.read(EV / "ask_eval_results.csv")
        st.dataframe(res[["qid", "question", "type", "mode", "relevance_at_5", "verdicts", "guardrail_pass", "note"]],
                     width="stretch", hide_index=True,
                     column_config={"relevance_at_5": st.column_config.ProgressColumn("Relevance@5", min_value=0,
                                                                                      max_value=100, format="%d%%"),
                                    "verdicts": st.column_config.TextColumn("Top-5 verdicts (Y/P/N)")})

if "history" not in st.session_state:
    st.session_state["history"] = []
typed = st.chat_input("Ask about Urban Company customers…")
q = typed or st.session_state.pop("ask_q", None)


def answer(question: str) -> dict:
    res, method = data.search(question, cl, ids, k=40)
    if res.empty:
        return {"q": question, "method": method, "empty": True, "cannot": data.cannot_answer(question)}
    res = res.merge(m[["record_id", "rating", "source", "full_text", "date"]], on="record_id", how="left")
    if method == "meaning":
        res = res[res.score >= 0.45]
    by_theme = res[res.theme != "Unassigned"].groupby("theme").record_id.nunique().sort_values(ascending=False)
    totals = rt[rt.record_id.isin(ids)].groupby("theme").record_id.nunique()
    return {"q": question, "method": method, "empty": res.empty, "res": res, "by_theme": by_theme, "totals": totals,
            "cannot": data.cannot_answer(question)}


if q:
    st.session_state["history"].insert(0, answer(q))

for a in st.session_state["history"][:5]:
    with st.chat_message("user"):
        st.write(a["q"])
    with st.chat_message("assistant", avatar="🔎"):
        if a.get("cannot"):
            st.warning(a["cannot"])
        if a["empty"]:
            st.write("No customer sentences match this. Try different or fewer words (e.g. “refund”, “late”, “AC damaged”).")
            continue
        res, bt = a["res"], a["by_theme"]
        lead = (f"Found <b>{res.record_id.nunique()}</b> closely matching customer sentences"
                + (f", most often about <b>{ui.esc(bt.index[0])}</b>" if len(bt) else "") + ".")
        st.html(f"<div style='font-size:1rem;margin-bottom:.4rem'>{lead}</div>")
        if len(bt):
            st.html("<div style='font-size:.85rem;color:#8a8a8a'>Themes these sentences belong to — and how many reviews "
                    "mention each theme in total (current filter):</div>")
            ui.hbar(bt.index.tolist()[:6], bt.tolist()[:6],
                    [f"{v} here · {int(a['totals'].get(t, 0)):,} reviews overall" for t, v in bt.head(6).items()], ui.BLUE)
        st.html("<div style='font-weight:700;font-size:.9rem;margin-top:.4rem'>What customers wrote</div>")
        ui.quotes([(r.sentence, data.cite(r._asdict())) for r in res.head(8).itertuples()], 8)
        with st.expander("Full original reviews behind this answer"):
            st.dataframe(res.drop_duplicates("record_id")[["full_text", "rating", "source", "record_id"]].head(40),
                         width="stretch", hide_index=True,
                         column_config={"full_text": st.column_config.TextColumn("Original review", width="large")})
        st.caption("Matched by meaning (AI model on this laptop)." if a["method"] == "meaning" else
                   "Matched by important words and their word families. Meaning-based matching runs on the laptop version.")
