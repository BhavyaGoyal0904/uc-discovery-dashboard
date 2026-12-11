"""Shared section: how the engine accounts for negativity bias and silent churn (shown on the Analysis page)."""

import streamlit as st

from lib import ui


def render(D, num: int) -> None:
    if "bias" not in D:
        return
    B = D["bias"]
    S, fn = B["summary"], B["summary"]["funnel"]
    ui.section(num, "Correcting for two biases",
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
