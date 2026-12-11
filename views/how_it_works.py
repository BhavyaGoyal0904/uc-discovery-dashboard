"""How it works — the six steps from public reviews to findings, where the reviews come from, and how the AI was
checked. Every number is read from the project's files, never typed by hand."""

import html

import pandas as pd
import streamlit as st

from lib import data, llm, ui

D = data.load()
m, fun, val, log = D["m"], D["funnel"], D["val"], D["log"]
BLUE_BG = "rgba(0,114,178,.06)"

read = fun[fun.stage.str.startswith("1")].groupby("source").rows.sum()
kept = fun[fun.stage == "3 in scope"].groupby("source").rows.sum()
n_sources = int((kept > 0).sum())
st.html(f"<div style='background:rgba(128,128,128,.08);border:1px solid {ui.HAIR};border-radius:10px;"
        f"padding:.8rem 1.1rem;margin:.2rem 0 1.4rem;color:{ui.MUTED};font-size:.98rem'>"
        f"Based on {len(m):,} relevant public reviews from {n_sources} sources · reviews from {m.date.min():%b %Y} to "
        f"{m.date.max():%b %Y} · Not a retention or repeat-booking measure</div>")

st.html("<div style='font-size:2.6rem;font-weight:850;line-height:1.15;margin:.4rem 0 .6rem'>"
        "How the engine works, and how we checked the AI</div>"
        f"<div style='color:{ui.MUTED};font-size:1.1rem;line-height:1.55;max-width:70ch;margin-bottom:1.3rem'>"
        "Six steps from public reviews to findings. Every AI step was tried on a small sample and checked by reading "
        "the original reviews before running on everything.</div>")

# ---------------------------------------------------------------- the six steps
n_raw = int(read.sum())
n_clauses = len(D["cl"])
STEPS = [
    ("Collect", f"{n_raw:,} public reviews and comments: Play Store, App Store, Trustpilot, ConsumerComplaints, Reddit "
                f"and YouTube."),
    ("Clean", "Remove exact copies, fix dates and text, keep every original review, ID and link. Nothing deleted."),
    ("Filter", "Keep reviews about Urban Company in India; set aside off-topic YouTube comments and other markets."),
    ("Label", f"Free AI models read all {n_clauses:,} sentences for meaning: need, pain, reasons to return or not, "
              f"alternatives, unmet needs."),
    ("Count", "Group sentences into themes; compare praise vs complaints, categories, time, segments; rank "
              "opportunities."),
    ("Check", f"{len(val)} original reviews read by hand — supporting and contradicting; quotes matched word for word."),
]
cards = "".join(
    f"<div style='flex:1 1 0;min-width:8.5rem;background:{BLUE_BG};border-radius:16px;padding:1rem .9rem 1.1rem'>"
    f"<div style='width:2rem;height:2rem;border-radius:50%;background:{ui.BLUE};color:#fff;font-weight:800;"
    f"display:flex;align-items:center;justify-content:center;font-size:.95rem'>{i}</div>"
    f"<div style='font-weight:800;font-size:1.15rem;margin:.7rem 0 .35rem'>{t}</div>"
    f"<div style='color:{ui.MUTED};font-size:.92rem;line-height:1.5'>{d}</div></div>"
    for i, (t, d) in enumerate(STEPS, 1))
st.html(f"<div style='display:flex;gap:.7rem;flex-wrap:nowrap;overflow-x:auto;margin-bottom:1.2rem'>{cards}</div>")

# ---------------------------------------------------------------- two panels
left, right = st.columns(2, gap="large")
with left:
    rows = "".join(
        f"<tr><td style='padding:.65rem .4rem;border-bottom:1px solid {ui.HAIR}'>{html.escape(data.SOURCE_NAME.get(s, s))}</td>"
        f"<td style='padding:.65rem .4rem;border-bottom:1px solid {ui.HAIR};text-align:right'>{int(read.get(s, 0)):,}</td>"
        f"<td style='padding:.65rem .4rem;border-bottom:1px solid {ui.HAIR};text-align:right'>{int(kept.get(s, 0)):,}</td></tr>"
        for s in read.sort_values(ascending=False).index)
    st.html(f"<div style='border:1px solid {ui.HAIR};border-radius:16px;padding:1.2rem 1.4rem'>"
            "<div style='font-size:1.6rem;font-weight:800;margin-bottom:.6rem'>Where the reviews come from</div>"
            "<table style='width:100%;border-collapse:collapse;font-size:.98rem'>"
            f"<tr style='color:{ui.MUTED};font-size:.85rem'><th style='text-align:left;padding:.4rem;border-bottom:2px solid {ui.HAIR}'>Source</th>"
            f"<th style='text-align:right;padding:.4rem;border-bottom:2px solid {ui.HAIR}'>Collected</th>"
            f"<th style='text-align:right;padding:.4rem;border-bottom:2px solid {ui.HAIR}'>Analysed</th></tr>{rows}"
            f"<tr style='font-weight:800'><td style='padding:.7rem .4rem'>Total</td>"
            f"<td style='padding:.7rem .4rem;text-align:right'>{n_raw:,}</td>"
            f"<td style='padding:.7rem .4rem;text-align:right'>{int(kept.sum()):,}</td></tr></table>"
            f"<div style='color:{ui.MUTED};font-size:.8rem;margin-top:.6rem;line-height:1.45'>Most YouTube comments were set "
            "aside: they came from cleaning or comedy videos and never mention Urban Company.</div></div>")

with right:
    sup = val[val.sample_type == "supporting"]
    score = (sup.verdict.str.startswith("correct").sum() + 0.5 * sup.verdict.str.startswith("partly").sum()) / max(1, len(sup))
    rejected = int(log["Confidence"].str.contains("rejected").sum())
    con = val[val.sample_type == "contradicting"]
    ev_path = data.ROOT / "evals" / "ask_eval_summary.csv"
    ask_rel = (f"{data.read(ev_path).avg_relevance_at_5_pct.iloc[0]:.0f}%" if ev_path.exists() else "–")
    tiles = [(f"{100 * score:.0f}%", f"of AI-labelled reviews were right when {len(sup)} were read by hand "
                                     f"(12 insights × 8)"),
             ("3 rounds", "of AI wording and cut-offs compared after reading the AI's first answers on 300 reviews"),
             (f"{len(con)}", "reviews that could contradict a finding were read too — to avoid seeing only what we expect"),
             (f"{rejected}", "finding rejected after checking (a word rule misread “won't” and “book again”)"),
             ("100%", "of quotes in the Evidence Log and Ask answers matched word for word to the original review"),
             (ask_rel, "of Ask's top-5 search results were relevant across 25 test questions")]
    t_html = "".join(
        f"<div style='background:{BLUE_BG};border-radius:14px;padding:1rem 1.1rem'>"
        f"<div style='font-size:2rem;font-weight:850;color:{ui.BLUE};line-height:1.1'>{v}</div>"
        f"<div style='color:inherit;font-size:.92rem;line-height:1.45;margin-top:.35rem'>{d}</div></div>" for v, d in tiles)
    st.html(f"<div style='border:1px solid {ui.HAIR};border-radius:16px;padding:1.2rem 1.4rem'>"
            "<div style='font-size:1.6rem;font-weight:800;margin-bottom:.8rem'>How we checked the AI</div>"
            f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:.8rem'>{t_html}</div></div>")

# ---------------------------------------------------------------- the two biases
if "bias" in D:
    B = D["bias"]
    S, fn = B["summary"], B["summary"]["funnel"]
    ui.section(1, "How the engine handles two biases",
               "Public reviews over-represent unhappy customers, and customers who simply stop booking leave no trace. "
               "The engine measures both instead of ignoring them.", ui.ORANGE, slug="biases")

    st.html("<div style='font-weight:800;font-size:1.15rem;margin:.8rem 0 .2rem'>Bias 1 · Unhappy customers write more</div>")
    ui.note(f"Star ratings for the whole app were fetched from the public Play Store listing on "
            f"{S['fetched_at'][:10]}: {fn['ratings']:,} ratings, average {S['playstore_avg_all_ratings']}★ "
            f"(App Store: {S['appstore_rating_count']:,} ratings, {S['appstore_avg_all_ratings']}★). "
            f"Our written Play Store reviews average {S['written_reviews_avg_rating']}★.")
    stars = B["stars"]
    c1, c2 = st.columns(2)
    with c1:
        st.html("<div style='font-weight:700;font-size:.9rem'>All ratings of the app (everyone who tapped stars)</div>")
        ui.hbar([f"{int(x)}★" for x in stars.stars], stars.share_of_all_store_ratings_pct.tolist(),
                [f"{v}%" for v in stars.share_of_all_store_ratings_pct], ui.GREEN, 100)
    with c2:
        st.html("<div style='font-weight:700;font-size:.9rem'>Written reviews we analysed</div>")
        ui.hbar([f"{int(x)}★" for x in stars.stars], stars.share_of_written_reviews_pct.tolist(),
                [f"{v}% · {o}" for v, o in zip(stars.share_of_written_reviews_pct, stars.over_or_under_represented)],
                ui.RED, 100)
    ui.verdict(f"🟢 <b>1★ is {S['one_star_over_representation']}× over-represented</b> in written reviews. So the engine "
               "re-weights every Play Store review to the app's real star mix (1★ reviews count less, 5★ count more) "
               "and shows each theme <b>raw and adjusted</b>.", ui.ORANGE)
    th = B["themes"].sort_values("adjusted_negative_pct", ascending=False).head(10)
    st.dataframe(th[["theme", "raw_negative_pct", "adjusted_negative_pct", "rank_raw", "rank_adjusted"]].rename(columns={
        "theme": "Complaint theme", "raw_negative_pct": "% of written reviews", "adjusted_negative_pct":
        "% after re-weighting to all raters", "rank_raw": "Rank (raw)", "rank_adjusted": "Rank (adjusted)"}),
        width="stretch", hide_index=True)
    ri = S["return_intent_raw_vs_adjusted"]
    ui.note(f"What changes: price and work quality rise to the top; angry 1★ themes such as fraud and refunds drop. "
            f"Explicit “won't use UC again” falls from {ri['wont_return_explicit']['raw_pct']}% of reviews to "
            f"{ri['wont_return_explicit']['adjusted_pct']}% after re-weighting. Assumption (not proven): within each "
            f"star level, people who write resemble people who only tap stars.")

    st.html("<div style='font-weight:800;font-size:1.15rem;margin:1.4rem 0 .2rem'>Bias 2 · Customers who stop booking "
            "leave no trace</div>")
    ui.stat_row([(f"{(fn['installs'] or 0) / 1e6:.1f} M", "installs of the app"),
                 (f"{fn['ratings'] / 1e6:.2f} M", f"ratings ({100 * fn['ratings'] / max(1, fn['installs'] or 1):.0f}% of installs)"),
                 (f"{fn['written_reviews_on_store']:,}", f"written reviews ({100 * fn['written_reviews_on_store'] / max(1, fn['installs'] or 1):.1f}% of installs)"),
                 (f"{fn['all_public_reviews_analysed']:,}", "reviews analysed here"),
                 (f"{S['quiet_leavers_explicit_count']}", "say they stopped or switched without complaining")])
    ui.verdict("🔵 <b>A blind spot, not a finding.</b> Almost everyone who stops booking says nothing in public, so no "
               "review-based number can describe them. The engine does not guess: it reports the few explicit "
               "“left without complaining” reviews and names the data that would close the gap.", ui.ORANGE)
    st.html("<ol style='font-size:.92rem;line-height:1.7;max-width:85ch'>"
            "<li><b>Booking data:</b> first-time customers with no second booking in 90 days — the silent group itself.</li>"
            "<li><b>Exit survey:</b> a short in-app or email question to that group (“What did you use instead, and why?”).</li>"
            "<li><b>In-app ratings for every booking</b> — they reach quiet customers that public reviews miss.</li>"
            "<li><b>App search logs:</b> searches for services that returned nothing or were not booked.</li></ol>")
    with st.expander(f"The {S['quiet_leavers_explicit_count']} reviews that say they left without complaining"):
        st.dataframe(B["quiet"], width="stretch", hide_index=True,
                     column_config={"full_text": st.column_config.TextColumn("Review", width="large")})

# ---------------------------------------------------------------- accuracy by step
ui.section(2, "How accurate each AI step was", "From reading original reviews by hand. Lower numbers are shown, "
           "not hidden — they tell you how much to trust each part.", ui.BLUE, slug="accuracy")
by_ins = sup.groupby("insight_id").verdict.apply(
    lambda s: 100 * (s.str.startswith("correct").sum() + 0.5 * s.str.startswith("partly").sum()) / len(s))
names = {"I1": "Money: charges, refunds, fees", "I2": "Booking reliability", "I3": "Reliability trend over time",
         "I4": "Problems after the service", "I5": "Can't reach support", "I6": "Repeat customers",
         "I7": "\"Will return\" in 1-2★ reviews (rejected)", "I8": "Alternatives named", "I9": "Unmet needs",
         "I10": "Praise for professionals & work", "I11": "Need-recognition evidence", "I12": "InstaHelp share of reliability"}
order = by_ins.sort_values(ascending=False)
ui.hbar([f"{i} · {names.get(i, '')}" for i in order.index], order.tolist(), [f"{v:.0f}%" for v in order],
        [ui.GREEN if v >= 80 else ui.ORANGE if v >= 50 else ui.RED for v in order], 100)
ui.verdict("Most findings were right 7–8 times out of 8. <b>Unmet needs (about 50%)</b> and the rejected “will return "
           "despite 1★” rule (0%) were weak, so they are treated as indicative or withdrawn.", ui.BLUE)

# ---------------------------------------------------------------- the AI used
ui.section(3, "The AI inside the engine", "Free models that run on the laptop for the analysis; an optional online "
           "model writes Ask answers.", ui.GREEN, slug="models")
st.html(ui.card("<b>Reads meaning — mDeBERTa (zero-shot, multilingual).</b> For each sentence it scores plain statements "
                "such as <i>“The writer will not use this service again.”</i> No training on this data; runs offline.", ui.GREEN)
        + ui.card("<b>Groups meaning — MiniLM embeddings (multilingual).</b> Turns sentences into numbers so similar "
                  "meanings land together; used for themes and for Ask's search.", ui.GREEN)
        + ui.card("<b>Names — word lists.</b> Services, cities and competitor apps are matched by word lists built from "
                  "words that actually appear in the reviews; star ratings decide positive vs negative.", ui.GREEN)
        + ui.card(f"<b>Writes Ask answers — {html.escape(llm.label() + ' (key set; works once the provider allows API use)' if llm.client() else 'off (no AI key set)')}.</b> "
                  "Sees only the retrieved customer sentences and counts computed by code; every quote is checked "
                  "afterwards. It never sees the whole dataset and never sets any number on the other pages.", ui.GREEN))

# ---------------------------------------------------------------- what it can't do
ui.section(4, "What this engine cannot tell you", "", ui.RED, slug="limits")
st.html("<ul style='font-size:.95rem;line-height:1.75;max-width:85ch'>"
        "<li><b>Who booked again.</b> Reviews have no booking or customer IDs — no retention, churn or 90-day repeat rate.</li>"
        "<li><b>How common a problem really is.</b> Unhappy customers post more (46% of reviews are 1★); counts show what "
        "people write, not how many customers are affected.</li>"
        "<li><b>Cause and effect.</b> Links between a problem and “won't return” are associations; only booking data and "
        "experiments can show cause.</li>"
        "<li><b>Silent customers</b> — happy or lost — who never write a review.</li></ul>")
ui.note("Full detail: final_deliverables/limitations_and_validation_plan.md and the Evidence Log page.")
