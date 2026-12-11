"""Opportunities — what to look at first, every opportunity with its evidence, how they were scored,
and what to validate with booking data."""

import streamlit as st

from lib import data, ui

D = data.load()
m, rt, cl, opp, log = D["m"], D["rt"], D["cl"], D["opp"], D["log"]
f = data.filtered(m)
ids = set(f.record_id)

ui.page_title("Opportunities", "Problem areas worth acting on, ranked by the strength of the customer evidence. All are "
              "customer-side ideas — information, trust, convenience, control — with no discounts, memberships, price "
              "changes or changes to professionals' earnings or operations.")
ui.note("🔵 <b>None of these is shown to increase 90-day repeat bookings.</b> That needs booking data and an experiment "
        "(Part 4). “Won't return” and “switching” below are what reviewers <i>said</i>, not what they did.")

base_wont = 100 * (f.return_intent == "wont_return_explicit").mean()
base_alt = 100 * (f.alternative_direction == "prefers / switched to the alternative").mean()


def stats(name):
    o = data.OPPS[name]
    sub = rt[rt.theme.isin(o["themes"]) & rt.review_polarity_for_theme.isin(["negative", "both"]) & rt.record_id.isin(ids)]
    s = f[f.record_id.isin(set(sub.record_id))]
    n = max(1, len(s))
    return s, len(s), 100 * (s.return_intent == "wont_return_explicit").sum() / n, \
        100 * (s.alternative_direction == "prefers / switched to the alternative").sum() / n


opp = opp.sort_values(["total_score_of_18", "unique_reviews"], ascending=False)
colours = [ui.GREEN, ui.BLUE, ui.SKY, ui.ORANGE, ui.PINK, ui.GREY]

# PART 1 ----------------------------------------------------------------
lead = opp.iloc[0].opportunity
s, n, w, a = stats(lead)
ui.section(1, "What to look at first", "", ui.GREEN, slug="first")
ui.verdict(f"<b>{lead}.</b> {data.OPPS[lead]['problem']} 🟢 {n:,} reviews describe it; {w:.1f}% of them say they won't "
           f"use UC again (all reviews: {base_wont:.1f}%) and {a:.1f}% prefer or switched to an alternative "
           f"(all reviews: {base_alt:.1f}%).", ui.GREEN)
st.html("<table style='font-size:.92rem;line-height:1.5;max-width:860px;margin:.4rem 0'>"
        + "".join(f"<tr><td style='padding:.25rem .8rem .25rem 0;color:{ui.MUTED};vertical-align:top;white-space:nowrap'>"
                  f"{k}</td><td style='padding:.25rem 0'>{ui.esc(v)}</td></tr>"
                  for k, v in [("What customers experience", data.OPPS[lead]["experience"]),
                               ("Possible product direction", data.OPPS[lead]["direction"]),
                               ("Confidence", data.OPPS[lead]["confidence"]),
                               ("Limitations", data.OPPS[lead]["limits"])]) + "</table>")
ui.quotes(data.theme_quotes(cl, m, data.OPPS[lead]["themes"], ids, "negative", 3), 3)

# PART 2 ----------------------------------------------------------------
ui.section(2, "Every opportunity, with its evidence", "Ranked by score. Counts follow the sidebar filters.",
           ui.BLUE, slug="all")
for i, r in enumerate(opp.itertuples()):
    o = data.OPPS[r.opportunity]
    s, n, w, a = stats(r.opportunity)
    conf_col = ui.GREEN if o["confidence"].startswith("High") else ui.ORANGE if o["confidence"].startswith("Medium") else ui.GREY
    qs = "".join(ui.quote(t, c) for t, c in data.theme_quotes(cl, m, o["themes"], ids, "negative", 2, seed=i))
    st.html(ui.card(
        f"<div style='font-weight:750;font-size:1.05rem'>#{r.rank} · {ui.esc(r.opportunity)} "
        f"{ui.chip(f'score {int(r.total_score_of_18)}/18', colours[i])}{ui.chip(o['confidence'].split(' (')[0], conf_col)}</div>"
        f"<div style='margin:.35rem 0;font-size:.9rem'>{ui.esc(o['problem'])}</div>"
        f"<div style='font-size:.84rem;color:{ui.MUTED}'>🟢 <b>{n:,}</b> reviews · <b>{w:.1f}%</b> say won't return "
        f"(all: {base_wont:.1f}%) · <b>{a:.1f}%</b> prefer an alternative (all: {base_alt:.1f}%)</div>"
        f"<div style='font-size:.86rem;margin-top:.35rem'><b>Direction to validate:</b> {ui.esc(o['direction'])}</div>"
        + qs, colours[i]))
    with st.expander(f"Evidence and limits — {r.opportunity}"):
        st.markdown(f"**What customers experience:** {o['experience']}")
        st.markdown(f"**Limitations and alternative explanations:** {o['limits']}")
        for iid in o["insights"]:
            row = log[log["Insight ID"] == iid].iloc[0]
            st.markdown(f"**Evidence Log {iid}** — {row['Validation']}")
        data.review_table(s, 50, f"opp{i}")

# PART 3 ----------------------------------------------------------------
ui.section(3, "How they were scored", "Each criterion 1 (low) – 3 (high). A structured judgement from the evidence — "
           "not a formula, and not proof of impact.", ui.ORANGE, slug="scoring")
cols = ["rank", "opportunity", "unique_reviews", "evidence_strength", "frequency", "severity", "relevance_to_2nd_booking",
        "product_influence", "feasibility_within_constraints", "total_score_of_18", "confidence"]
st.dataframe(opp[cols], width="stretch", hide_index=True)
ui.hbar(opp.opportunity.tolist(), opp.total_score_of_18.tolist(), [f"{int(v)}/18" for v in opp.total_score_of_18],
        colours, 18)
if "bias" in D:
    ui.note("⚖︎ <b>Bias check:</b> after re-weighting reviews to the app's real star mix (How it works), price is the "
            "most common complaint and work quality rises, while fraud and refund complaints drop — they come mostly "
            "from 1★ reviewers. Money clarity stays relevant through price, but its fraud/refund part is smaller than "
            "raw counts suggest.")
ui.verdict("Money clarity scores highest on every criterion; booking reliability and after-service problems tie "
           "second — reliability is more frequent, after-service has the stronger link to switching.", ui.ORANGE)

# PART 4 ----------------------------------------------------------------
ui.section(4, "What to validate next — with booking data", "", ui.SKY, slug="validate")
st.html("<ol style='font-size:.92rem;line-height:1.7;max-width:85ch'>"
        "<li><b>Measure the real 90-day repeat rate</b> per monthly cohort (first completed core-category booking; any "
        "completed booking within 90 days; excluding InstaHelp, redos, warranty and refunded jobs).</li>"
        "<li><b>Compare first-time customers who had each problem</b> on their first booking — a UC-initiated "
        "reschedule, an unexpected extra charge or fee, a refund delay, a post-service failure, an unresolved ticket — "
        "with those who didn't, controlling for category, city, price and month.</li>"
        "<li><b>Check the review bias:</b> do in-app ratings (for every booking) actually predict rebooking?</li>"
        "<li><b>Interview first-time customers who did not return</b> — how they noticed the next need, whether they "
        "remembered UC, what they did instead.</li>"
        "<li><b>Run an experiment</b> on the best-supported opportunity. Only an experiment can show a change increases "
        "repeat bookings.</li></ol>")
ui.note("Data needed: bookings (customer, category, city, dates, status, shown vs charged price), reschedule/cancel "
        "events with who initiated, charges & refunds, warranty claims, support tickets, in-app ratings, app events.")
