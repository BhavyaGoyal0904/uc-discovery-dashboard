"""Ask — type a question, get a short answer written only from real customer reviews, with numbered sources.
Below it: browse every review with simple filters."""

import html
import re

import pandas as pd
import streamlit as st

from lib import data, llm, ui

D = data.load()
m, cl, rt = D["m"], D["cl"], D["rt"]
f = data.filtered(m)
ids = set(f.record_id)
AI = llm.client() is not None
CAP = llm.MAX_AI_ANSWERS_PER_SESSION

st.title("Ask")
st.html(f"<div style='color:{ui.MUTED};font-size:1.02rem;margin:-.5rem 0 .8rem;max-width:80ch;line-height:1.55'>"
        "Answers come only from the collected customer reviews, with the reviews shown as sources. "
        "It won't guess or state retention rates.</div>")

EXAMPLES = ["Why do customers say they won't book again?", "What do customers expect once a booking is complete?",
            "Why do customers switch to local providers or other apps?"]
st.session_state.setdefault("ask_box", "")
st.session_state.setdefault("ai_used", 0)
st.session_state.setdefault("last", None)


def _pick(q):
    st.session_state["ask_box"] = q
    st.session_state["go"] = True


c1, c2 = st.columns([5, 1])
c1.text_input("Your question", key="ask_box", label_visibility="collapsed",
              placeholder="e.g. How do customers describe why they did or did not book again?")
if c2.button("Ask", type="primary", width="stretch"):
    st.session_state["go"] = True
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    cols[i].button(ex, key=f"ex{i}", width="stretch", on_click=_pick, args=(ex,))
left = max(0, CAP - st.session_state["ai_used"])
st.html(f"<div style='color:{ui.MUTED};font-size:.88rem;margin:.2rem 0 1rem'>"
        + (f"{left} of {CAP} questions left this visit · free AI models, so it can be busy at times"
           if AI else "AI answers are off (no AI key set) — showing the matching customer sentences instead") + "</div>")


# ---------------------------------------------------------------- build an answer
def source_line(r) -> str:
    year = pd.Timestamp(r.date).year if pd.notna(r.date) else ""
    link = (f" · <a href='{html.escape(str(r.url))}' target='_blank'>open</a>"
            if isinstance(r.url, str) and r.url.startswith("http") else "")
    star = f"{int(r.rating)}★ · " if pd.notna(r.rating) else ""
    return f"{star}{r.source_name}, {year}{link}"


def ask(question: str) -> dict:
    out = {"q": question, "cannot": data.cannot_answer(question)}
    if AI and st.session_state["ai_used"] < CAP:
        try:
            with st.spinner("Reading the customer reviews…"):
                phrases = llm.expand(question)
                ev, stats = llm.gather(question, phrases, cl, m, rt, ids)
                if ev.empty:
                    return {**out, "mode": "none"}
                raw = llm.answer_text(question, ev, stats)
            st.session_state["ai_used"] += 1
            text, cited = llm.renumber(raw, ev)
            return {**out, "mode": "ai", "text": text, "cited": cited, "ev": ev, "phrases": phrases,
                    "check": llm.check(raw, ev)}
        except Exception as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            out["error"] = {429: "the free AI model is busy or its limit was reached",
                            401: "the AI key was not accepted"}.get(code, f"the AI service failed ({type(exc).__name__})")
    res, _ = data.search(question, cl, ids, k=40)
    if res.empty:
        return {**out, "mode": "none"}
    res = res.merge(m[["record_id", "rating", "source", "source_name", "date", "url", "full_text"]], on="record_id")
    res = res.drop_duplicates("record_id").head(8)
    bt = res[res.theme != "Unassigned"].theme.value_counts()
    totals = rt[rt.record_id.isin(ids)].groupby("theme").record_id.nunique()
    text = (f"{len(res)} customer reviews match this question most closely"
            + (f"; most are about <b>{html.escape(bt.index[0])}</b> ({int(totals.get(bt.index[0], 0)):,} reviews mention "
               f"this overall)" if len(bt) else "") + ". Read them below [1]–[" + str(len(res)) + "].")
    return {**out, "mode": "evidence", "text": text, "cited": res}


if st.session_state.pop("go", False) and st.session_state["ask_box"].strip():
    st.session_state["last"] = ask(st.session_state["ask_box"].strip())

# ---------------------------------------------------------------- show the answer card
a = st.session_state["last"]
if a:
    if a.get("cannot"):
        st.warning(a["cannot"])
    if a.get("error"):
        st.info(f"AI answer unavailable right now ({a['error']}); showing the matching customer reviews instead.")
    if a["mode"] == "none":
        st.info("No customer reviews match this question. Try different words.")
    else:
        body = html.escape(a["text"]) if a["mode"] == "ai" else a["text"]
        body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", body)
        paras = "".join(f"<p style='margin:0 0 .7rem'>{p.strip()}</p>" for p in body.split("\n") if p.strip())
        items = "".join(
            f"<li style='margin:.45rem 0;line-height:1.5'>“{html.escape(str(r.sentence if a['mode'] == 'ai' else r.full_text)[:320])}”"
            f"<span style='color:{ui.MUTED};font-size:.86rem'> · {source_line(r)}</span></li>"
            for r in a["cited"].itertuples())
        tag = "ANSWER" if a["mode"] == "ai" else "MATCHING REVIEWS"
        st.html(f"<div style='border:1px solid {ui.HAIR};border-radius:14px;padding:1.3rem 1.5rem;margin:.5rem 0 1rem'>"
                f"<div style='font-size:.78rem;font-weight:800;letter-spacing:.12em;color:{ui.MUTED};margin-bottom:.6rem'>"
                f"{tag}</div><div style='font-size:1.12rem;line-height:1.6'>{paras}</div>"
                f"<ol style='margin:.6rem 0 0 1.2rem;padding:0;font-size:.98rem'>{items}</ol></div>")
        if a["mode"] == "ai":
            chk = a["check"]
            note = (f"✓ {chk['quotes']} quote(s) checked word for word against the reviews" if not chk["unverified"]
                    else f"⚠︎ {len(chk['unverified'])} quoted phrase(s) not found word for word — treat with care")
            ui.note(f"{note} · written by {llm.label()} from {a['ev'].record_id.nunique()} retrieved reviews · "
                    f"search phrases: " + " · ".join(f"<i>{html.escape(p)}</i>" for p in a["phrases"]))
            with st.expander("All the evidence the AI was given"):
                st.dataframe(a["ev"][["eid", "sentence", "rating", "source_name", "theme", "record_id", "full_text"]],
                             width="stretch", hide_index=True,
                             column_config={"full_text": st.column_config.TextColumn("Full review", width="large")})

# ---------------------------------------------------------------- browse
st.html(f"<hr style='border:none;border-top:1px solid {ui.HAIR};margin:2rem 0 1rem'>")
h, s1, s2, s3 = st.columns([2.2, 1.3, 1.6, 1.1])
h.html("<div style='font-size:2.1rem;font-weight:800;line-height:1.1;margin-top:1.3rem'>Browse the reviews</div>")
src = s1.selectbox("Source", ["All sources"] + sorted(f.source_name.unique()))
themes = sorted(rt[rt.theme_kind == "specific"].theme.unique())
reason = s2.selectbox("Reason", ["All reasons"] + themes)
years = sorted(f.date.dt.year.unique())
yr = s3.selectbox("Year", ["All years"] + [f"{y} onward" for y in years])
with st.expander("More filters"):
    x1, x2, x3 = st.columns(3)
    stars = x1.multiselect("Star rating", ["1★", "2★", "3★", "4★", "5★", "No rating"], default=[])
    words = x2.text_input("Contains the words", placeholder="e.g. refund, rescheduled")
    order = x3.selectbox("Order", ["Most serious first", "Newest first", "Longest first"])

b = f
if src != "All sources":
    b = b[b.source_name == src]
if reason != "All reasons":
    b = b[b.record_id.isin(set(rt[rt.theme == reason].record_id))]
if yr != "All years":
    b = b[b.date.dt.year >= int(yr.split()[0])]
if stars:
    b = b[b.rating_label.isin(stars)]
if words:
    b = b[b.full_text.str.contains(words, case=False, na=False, regex=False)]
if order == "Most serious first":
    b = b.assign(_w=(b.return_intent == "wont_return_explicit").astype(int), _r=b.rating.fillna(3)) \
         .sort_values(["_r", "_w", "word_count"], ascending=[True, False, False])
elif order == "Newest first":
    b = b.sort_values("date", ascending=False)
else:
    b = b.sort_values("word_count", ascending=False)
st.html(f"<div style='color:{ui.MUTED};font-size:1.05rem;margin:.4rem 0 .6rem'>{len(b):,} reviews · {order.lower()}</div>")
per = 20
pages = max(1, (len(b) + per - 1) // per)
page = st.number_input("Page", 1, pages, 1, label_visibility="collapsed") if pages > 1 else 1
rows = b.iloc[(page - 1) * per: page * per]
cards = []
for r in rows.itertuples():
    tags = "".join(ui.chip(t, ui.BLUE) for t in str(r.themes_specific).split(" | ")[:3] if t and t != "nan")
    cards.append(ui.card(f"<div style='font-size:.95rem;line-height:1.5'>“{html.escape(str(r.full_text)[:600])}”</div>"
                         f"<div style='color:{ui.MUTED};font-size:.8rem;margin:.35rem 0 .2rem'>{source_line(r)} · "
                         f"{r.date:%d %b %Y} · {r.record_id}</div>{tags}",
                         ui.RED if (r.rating or 3) <= 2 else ui.GREEN if (r.rating or 3) >= 4 else ui.HAIR))
st.html("".join(cards))
if pages > 1:
    ui.note(f"Page {page} of {pages:,} — change the page number above the list.")

# ---------------------------------------------------------------- evaluation
EV = data.ROOT / "evals"
if (EV / "ask_eval_summary.csv").exists():
    with st.expander("📏 How well does Ask find the right reviews? — evaluation on 25 test questions"):
        summ = data.read(EV / "ask_eval_summary.csv")
        st.dataframe(summ, width="stretch", hide_index=True)
        st.dataframe(data.read(EV / "ask_eval_results.csv")[["qid", "question", "type", "mode", "relevance_at_5", "note"]],
                     width="stretch", hide_index=True,
                     column_config={"relevance_at_5": st.column_config.ProgressColumn("Relevance@5", min_value=0,
                                                                                      max_value=100, format="%d%%")})
