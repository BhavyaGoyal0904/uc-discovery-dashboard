"""Data Bank — what was read, what was set aside and why, where the data is thinnest,
how each review was read, and every review, readable."""

import pandas as pd
import streamlit as st

from lib import data, ui

D = data.load()
m = D["m"]
f = data.filtered(m)
fun, inv, log = D["funnel"], D["inventory"], D["log"]

ui.page_title("Data Bank", "Every public review this engine read about Urban Company in India — where it came from, "
              "what was set aside and why, and how each one was read. Nothing here is a finding yet: this is the "
              "evidence the findings are counted from.")

read_total = int(fun[fun.stage.str.startswith("1")].rows.sum())
in_scope = int(fun[fun.stage == "3 in scope"].rows.sum())
ui.stat_row([(f"{len(inv)}", "CSV files inspected"), (f"{read_total:,}", "feedback rows read"),
             (f"{in_scope:,}", "reviews analysed"), (f"{m.date.min():%b %Y} – {m.date.max():%b %Y}", "review dates"),
             (f"{len(f):,}", "reviews in the current filter")])

# PART 1 ----------------------------------------------------------------
ui.section(1, "What was read", "Seven sources of customer feedback, plus two company documents read for context and "
           "five earlier copies of the same data that were set aside to avoid counting anything twice.",
           ui.BLUE, slug="what-was-read")
scope = fun[fun.stage == "3 in scope"].sort_values("rows", ascending=False)
ui.hbar([data.SOURCE_NAME.get(s, s) for s in scope.source], scope.rows.tolist(),
        [f"{r:,} ({100 * r / in_scope:.1f}%)" for r in scope.rows], ui.BLUE)
ps = int(scope[scope.source == "playstore"].rows.sum())
ui.verdict(f"<b>{100 * ps / in_scope:.0f}% of what was analysed is Google Play reviews.</b> Everything else — App Store, "
           f"Reddit, Trustpilot, ConsumerComplaints, YouTube — adds {in_scope - ps:,} reviews.", ui.BLUE)
with st.expander("All 14 files and what each one is"):
    st.dataframe(inv[["file", "role", "rows", "columns", "exact_duplicate_rows", "date_min", "date_max", "description"]],
                 width="stretch", hide_index=True)

# PART 2 ----------------------------------------------------------------
ui.section(2, "What was set aside", "Nothing was deleted: every row left out is logged with its reason.",
           ui.ORANGE, slug="set-aside")
ex = fun[fun.stage.str.startswith("2") | (fun.stage.str.startswith("3") & (fun.stage != "3 in scope"))]
exg = ex.assign(reason=ex.stage.str[2:].str.replace("excluded: ", "", regex=False)).groupby("reason").rows.sum() \
        .sort_values(ascending=False)
ui.hbar(exg.index.str.capitalize().tolist(), exg.tolist(), None, ui.ORANGE)
ui.verdict(f"<b>{int(exg.sum()):,} rows were set aside</b> — almost all YouTube comments on cleaning or comedy videos "
           f"that never mention Urban Company. 187 reviews naming another market (UAE, Saudi, Singapore) and 9 exact "
           f"duplicates were also removed.", ui.ORANGE)
ui.note("Text was standardised (dates, spacing, web symbols), but every original review, ID and URL was kept.")

# PART 3 ----------------------------------------------------------------
ui.section(3, "Where it is thinnest", "What the reviews can and cannot support.", ui.RED, slug="thinnest")
rd = m.rating_label.value_counts().reindex(["1★", "2★", "3★", "4★", "5★", "No rating"]).fillna(0)
c1, c2 = st.columns(2)
with c1:
    st.html("<div style='font-weight:700;font-size:.9rem'>Star ratings</div>")
    ui.hbar(rd.index.tolist(), rd.tolist(), [f"{int(v):,} ({100 * v / len(m):.0f}%)" for v in rd],
            [ui.RED, ui.ORANGE, ui.GREY, ui.SKY, ui.GREEN, ui.GREY])
with c2:
    st.html("<div style='font-weight:700;font-size:.9rem'>What each review tells us</div>")
    items = {"Names a service": (m.service_category.notna()).mean(), "Names a city": (m.city.notna()).mean(),
             "Enough detail to classify": (m.evidence == "sufficient").mean(),
             "Says first-time or repeat": (m.customer_history != "unclear").mean()}
    ui.hbar(list(items), [100 * v for v in items.values()], [f"{100 * v:.1f}%" for v in items.values()], ui.SKY, 100)
ui.verdict("<b>Unhappy customers post more</b> — 46% of reviews are 1★ and only 13% are 2–4★. Only 28% name a service "
           "and 1.6% a city, so category and city comparisons rest on a minority of reviews, and city results are "
           "counts only.", ui.RED)
ui.note("Reviews do not say whether the writer booked again. Nothing in this engine is a retention rate.")

# PART 4 ----------------------------------------------------------------
ui.section(4, "How each review was read", "Free AI models running offline — no review left the laptop.",
           ui.GREEN, slug="how-read")
st.html(ui.card("<b>1 · Split into clauses.</b> One review can hold several ideas — a pain point, a reason not to "
                "return and an alternative — so each review is split into short clauses (102,431 in all).", ui.GREEN)
        + ui.card("<b>2 · A zero-shot model reads each clause for meaning</b> (mDeBERTa) against plain statements such as "
                  "<i>“The writer will not use this service again.”</i> It reads meaning, not keywords.", ui.GREEN)
        + ui.card("<b>3 · Themes by meaning.</b> A multilingual embedding model (MiniLM) groups clauses; each theme is "
                  "named from real customer phrases. Clauses that don't fit stay unassigned instead of being forced.",
                  ui.GREEN)
        + ui.card("<b>4 · Names by word lists</b> — services, cities, other apps. Star ratings decide positive/negative "
                  "where a rating exists.", ui.GREEN)
        + ui.card("<b>5 · Checked by hand.</b> 140 original reviews were read against 12 insights — both supporting and "
                  "contradicting — and one finding was rejected. See the Evidence Log.", ui.GREEN))
val = D["val"]
acc = val[val.sample_type == "supporting"].groupby("insight_id").verdict.apply(
    lambda s: (s.str.startswith("correct").sum() + 0.5 * s.str.startswith("partly").sum()) / len(s))
ui.note("Accuracy in the hand check (supporting samples correct): " + ", ".join(
    f"{i} {100 * v:.0f}%" for i, v in acc.items()) + ". Most themes 7–8 out of 8; unmet needs about 5 out of 10.")

# PART 5 ----------------------------------------------------------------
ui.section(5, "Read the reviews", "Every analysed review, with its original file and row so it can be checked. "
           "Use the filters in the sidebar.", ui.BLUE, slug="browse")
q = st.text_input("Contains the words", placeholder="e.g. refund, rescheduled, local technician")
g = f
if q:
    g = g[g.full_text.str.contains(q, case=False, na=False, regex=False)]
c1, c2 = st.columns(2)
sent = c1.selectbox("Experience", ["All", "Positive (4–5★)", "Negative (1–2★)"])
th = c2.selectbox("Theme", ["All"] + sorted(D["rt"][D["rt"].theme_kind == "specific"].theme.unique()))
if sent.startswith("Positive"):
    g = g[g.seg_positive == True]  # noqa: E712
elif sent.startswith("Negative"):
    g = g[g.seg_negative == True]  # noqa: E712
if th != "All":
    g = g[g.record_id.isin(set(D["rt"][D["rt"].theme == th].record_id))]
data.review_table(g, 100, "databank")
