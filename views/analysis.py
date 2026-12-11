"""Analysis — what customers write about, praise vs complaints, returning vs not, repeat customers,
alternatives, unmet needs, categories, time, and what reviews cannot tell us. Follows the sidebar filters."""

import pandas as pd
import streamlit as st

from lib import bias_view, data, ui

D = data.load()
m, rt, cl = D["m"], D["rt"], D["cl"]
f = data.filtered(m)
ids = set(f.record_id)
N = max(1, len(f))

ui.page_title("Analysis", "What Urban Company customers write about — what they praise, what goes wrong, why they "
              "say they'd come back or not, and where they go instead. 🟢 = the customer's own explicit words or star "
              "rating · 🟡 = AI-inferred or an association · 🔵 = an untested idea.")
if data.is_filtered(m, f):
    ui.note(f"<b>Filtered:</b> {len(f):,} of {len(m):,} reviews (change the filters in the sidebar).")


def own_words(df, col, n=3, seed=3):
    x = df[df[col].fillna("") != ""]
    if x.empty:
        return []
    x = x.sample(min(len(x), 40), random_state=seed)
    out = []
    for _, r in x.iterrows():
        s = str(r[col]).split(" | ")[0]
        s = s.split(": ", 1)[1] if col == "alternatives" and ": " in s else s
        if 5 <= len(s.split()) <= 40:
            out.append((s, data.cite(r)))
        if len(out) == n:
            break
    return out


# PART 1 ----------------------------------------------------------------
tc = data.theme_counts(rt, ids)
ui.section(1, "What customers write about most", "Specific experiences only — general praise (“very good service”) and "
           "general anger (“worst app”) are counted separately below.", ui.BLUE, slug="themes")
top = tc.head(14)
ui.hbar(top.index.tolist(), top.reviews.tolist(),
        [f"{r:,} reviews · {p:.1f}% · 👍 {a:,} / 👎 {b:,}" for r, p, a, b in zip(top.reviews, top.pct, top.positive, top.negative)],
        [ui.RED if b > a else ui.GREEN for a, b in zip(top.positive, top.negative)])
if len(tc):
    t0 = tc.index[0]
    ui.verdict(f"🟡 <b>{t0}</b> is the most common specific experience — {int(tc.reviews.iloc[0]):,} reviews "
               f"({tc.pct.iloc[0]:.1f}% of those shown). Red bars are mostly complaints, green mostly praise.", ui.BLUE)
gen = rt[rt.record_id.isin(ids) & (rt.theme_kind == "general")].groupby("theme").record_id.nunique()
ui.note("Plus general feelings with no reason given: " + ", ".join(f"{k} {v:,}" for k, v in gen.items())
        + ". Counts show what people write, not how many customers are affected.")
if "bias" in D:
    bt = D["bias"]["themes"].sort_values("adjusted_negative_pct", ascending=False).head(3).theme.tolist()
    ui.note("⚖︎ <b>Adjusted for “unhappy people write more”</b> (re-weighted to the app's 2.16 M star ratings), the top "
            "complaint themes become: " + " · ".join(bt) + ". See Part 2 below.")
with st.expander("Read the reviews behind a theme"):
    th = st.selectbox("Theme", tc.index.tolist(), key="a_theme")
    pol = st.radio("Mentions", ["negative", "positive"], horizontal=True, key="a_pol")
    ui.quotes(data.theme_quotes(cl, m, [th], ids, pol, n=5), 5)
    data.review_table(f[f.record_id.isin(set(rt[(rt.theme == th)].record_id))], 50, "a_theme")

# PART 2 (biases) --------------------------------------------------------
bias_view.render(D, 2)

# PART 3 ----------------------------------------------------------------
ui.section(3, "What they praise vs what they complain about", "Positive mentions come from 4–5★ reviews and clauses; "
           "negative from complaints.", ui.GREEN, slug="praise-vs-complaint")
c1, c2 = st.columns(2)
with c1:
    st.html("<div style='font-weight:700;font-size:.9rem;color:#009E73'>Most praised</div>")
    p = tc.sort_values("positive", ascending=False).head(7)
    ui.hbar(p.index.tolist(), p.positive.tolist(), None, ui.GREEN)
with c2:
    st.html("<div style='font-weight:700;font-size:.9rem;color:#D55E00'>Most complained about</div>")
    n_ = tc.sort_values("negative", ascending=False).head(7)
    ui.hbar(n_.index.tolist(), n_.negative.tolist(), None, ui.RED)
ui.verdict("🟡 <b>Customers praise the professional and the job; they complain about the system around it</b> — "
           "scheduling, support, money and what happens after the service. 🔵 Whether this is <i>why</i> they rebook "
           "or not is a hypothesis for booking data.", ui.GREEN)
qa, qb = st.columns(2)
with qa:
    ui.quotes(data.theme_quotes(cl, m, ["Work quality of the job", "Professional behaviour & politeness"], ids, "positive"))
with qb:
    ui.quotes(data.theme_quotes(cl, m, ["Punctuality & schedule reliability (late, no-show, last-minute cancel/reschedule)",
                                        "Cannot reach human customer support / chatbot only"], ids, "negative"))

# PART 3 ----------------------------------------------------------------
ui.section(4, "What customers say about returning — and not returning", "These are statements in reviews, not "
           "behaviour. A positive review is not a returning customer; a negative review is not churn.", ui.ORANGE, slug="return")
ri = f.return_intent.value_counts()
lab = {"wont_return_explicit": "🟢 Says won't use UC again", "wont_return_implied": "🟡 Implies won't return (AI)",
       "will_return_explicit": "🟢 Says will use again / recommends", "will_return_implied": "🟡 Implies will return (AI)"}
keys = [k for k in lab if k in ri.index]
ui.hbar([lab[k] for k in keys], [int(ri[k]) for k in keys], [f"{int(ri[k]):,} ({100 * ri[k] / N:.1f}%)" for k in keys],
        [ui.RED, ui.PINK, ui.GREEN, ui.SKY][:len(keys)])
ui.verdict(f"Most reviews ({100 * ri.get('no_signal', 0) / N:.0f}%) say nothing about coming back. Where they do, "
           f"🟢 explicit “won't use again” ({int(ri.get('wont_return_explicit', 0)):,}) outnumbers “will use again” "
           f"({int(ri.get('will_return_explicit', 0)):,}).", ui.ORANGE)
ui.note("⚠︎ Validation found the explicit “will return” flag is unreliable inside 1–2★ reviews (Evidence Log I7), so "
        "reasons to return below use 4–5★ reviews only.")
wont = f[f.return_intent.isin(["wont_return_explicit", "wont_return_implied"])]
will = f[f.return_intent.isin(["will_return_explicit", "will_return_implied"]) & ((f.rating >= 4) | f.rating.isna())]
base = tc.pct
c1, c2 = st.columns(2)
for col, df_, title, colour, field in [(c1, wont, "Themes in “not returning” reviews", ui.RED, "reasons_not_to_return"),
                                       (c2, will, "Themes in “returning” reviews (4–5★)", ui.GREEN, "reasons_to_return")]:
    with col:
        st.html(f"<div style='font-weight:700;font-size:.9rem'>{title}</div>")
        t = data.theme_counts(rt, set(df_.record_id)).head(6)
        lift = (t.pct / base.reindex(t.index)).round(1)
        ui.hbar(t.index.tolist(), t.reviews.tolist(), [f"{r:,} · {l}× as common as overall" for r, l in zip(t.reviews, lift)], colour)
        ui.quotes(own_words(df_, field), 3)

# PART 4 ----------------------------------------------------------------
ui.section(5, "Customers who say they are repeat users", "🟢 Their own words — e.g. “I have been using UC for 3 years”, "
           "“regular customer”, “used to be great”.", ui.PINK, slug="repeat")
rep = f[f.seg_repeat_usage == True]  # noqa: E712
first = f[f.first_time_explicit == True]  # noqa: E712
neg_share = lambda d: 100 * (d.rating <= 2).sum() / max(1, d.rating.notna().sum())  # noqa: E731
ui.stat_row([(f"{len(rep):,}", "say they are repeat / long-time users"),
             (f"{neg_share(rep):.0f}%", "of them gave 1–2★"),
             (f"{int(rep.says_got_worse_over_time.sum()):,}", "say the service got worse over time"),
             (f"{len(first):,} · {neg_share(first):.0f}%", "say it was their first time · share 1–2★")])
ui.verdict("🟢 Self-described repeat customers are <b>not</b> a happy group — and that proves a negative review is not "
           "churn: these unhappy reviewers had kept booking. 🟢 Happy long-time users exist too.", ui.PINK)
worse = rep[rep.says_got_worse_over_time == True]  # noqa: E712
ui.quotes([(r.repeat_evidence.strip(), data.cite(r)) for _, r in worse.head(40).iterrows()
           if isinstance(r.repeat_evidence, str)], 3)
with st.expander("Read all repeat-customer reviews"):
    data.review_table(rep, 100, "rep")

# PART 5 ----------------------------------------------------------------
ui.section(6, "Alternatives outside Urban Company", "🟢 A named app, brand service centre, local provider, friend's "
           "recommendation, doing it yourself — and which way the customer leans.", ui.SKY, slug="alternatives")
al = f[f.seg_alternatives == True]  # noqa: E712
c1, c2 = st.columns(2)
with c1:
    ex = al.assign(t=al.alternative_types.fillna("").str.split(" \\| ")).explode("t")
    tt = ex.t.replace({"local_provider": "Local provider", "other_platform": "Another app", "brand_service_centre":
                       "Brand service centre", "friend_family_neighbour_recommendation": "Friends / family / neighbours",
                       "do_it_yourself": "Do it myself", "postpone_or_abandon": "Postpone / give up",
                       "whatsapp_or_community_group": "WhatsApp / society group"}).value_counts()
    ui.hbar(tt.index.tolist(), tt.tolist(), None, ui.SKY)
with c2:
    named = al.alternatives.str.lower().str.extractall(
        r"\b(snabbit|pronto|no ?broker\w*|just ?dial|housejoy|yes ?madam|sulekha)\b")[0].str.replace(" ", "")
    nv = named.value_counts()
    ui.hbar(nv.index.str.capitalize().tolist(), nv.tolist(), [f"{v} mentions" for v in nv], ui.BLUE)
dirn = al.alternative_direction.value_counts()
ui.verdict(f"🟢 <b>{int(dirn.get('prefers / switched to the alternative', 0)):,} reviewers prefer or switched to an "
           f"alternative</b> — mostly local providers and other apps — against "
           f"{int(dirn.get('prefers Urban Company over the alternative', 0))} who say UC is better.", ui.SKY)
ui.quotes(own_words(al[al.alternative_direction == "prefers / switched to the alternative"], "alternatives"), 3)
ui.note("Which way the customer leans is a rule-based reading — wrong about 1 time in 8 in the hand check.")

# PART 6 (new) -----------------------------------------------------------
NEXT_THEME = "Didn't know UC offered it / used another app for the next need"
ui.section(7, "Fine experience — but went elsewhere for the next need",
           "Customers whose Urban Company experience was fine, but who used another app or provider, or uninstalled, "
           "because they didn't know UC offered the next service.",
           ui.PINK, slug="moved-on")
nt = rt[(rt.theme == NEXT_THEME) & rt.record_id.isin(ids)]
unaware = f.says_unaware_uc_offers.eq(True) if "says_unaware_uc_offers" in f else False
nx = f[f.record_id.isin(set(nt.record_id)) | unaware]
by_src = nx.source_name.value_counts()
ui.stat_row([(f"{len(nx):,}", "reviews show this pattern"),
             (f"{100 * (nx.rating >= 3).sum() / max(1, nx.rating.notna().sum()):.0f}%" if nx.rating.notna().any() else "–",
              "rated 3★ or higher (where rated)"),
             (f"{int(nx.alternative_direction.eq('prefers / switched to the alternative').sum()):,}",
              "name the app or provider they used instead"),
             (f"{by_src.size}", "sources")])
if len(nx):
    ex2 = nx.assign(t=nx.alternative_types.fillna("").str.split(" \\| ")).explode("t")
    ex2 = ex2[ex2.t != ""]
    if len(ex2):
        tt2 = ex2.t.replace({"local_provider": "Local provider", "other_platform": "Another app",
                             "brand_service_centre": "Brand service centre",
                             "friend_family_neighbour_recommendation": "Friends / neighbours",
                             "whatsapp_or_community_group": "WhatsApp / society group"}).value_counts()
        ui.hbar(tt2.index.tolist(), tt2.tolist(), None, ui.PINK)
    nxt = nx.service_category.fillna("Not stated").str.split(" \\| ").explode().value_counts().head(8)
    st.html("<div style='font-weight:700;font-size:.9rem'>Services mentioned in these reviews</div>")
    ui.hbar(nxt.index.tolist(), nxt.tolist(), None, ui.SKY)
ui.hbar(by_src.index.tolist(), by_src.tolist(), None, ui.BLUE)
top_alt = nx.alternatives.fillna("").str.extract(r"^([a-z_]+):")[0].value_counts()
ui.verdict(f"🟢 <b>{len(nx):,} reviews</b> describe a fine Urban Company experience followed by using another app or "
           f"provider, or uninstalling, because they didn't know UC offered the next service. 🔵 Whether this changes "
           f"rebooking is a hypothesis to test with booking and search data.", ui.PINK)
ui.quotes(own_words(nx, "full_text", 4), 4)
with st.expander("Read all reviews in this pattern"):
    data.review_table(nx, 100, "moved_on")

# PART 7 ----------------------------------------------------------------
ui.section(8, "Unmet needs", "🟡 The AI flagged a request; the wording is the customer's own. Only about half the "
           "flags were real requests in the hand check — treat as indicative.", ui.ORANGE, slug="unmet")
un = D["unmet"]
ui.hbar(un.unmet_request_type.replace({"Other request": "Didn't fit a request type"}).tolist(), un.reviews.tolist(),
        None, ui.ORANGE)
ui.note("Counts are for all reviews (not filtered).")
req = f[f.unmet_needs.fillna("").str.contains(r"\b(please|pls|plz|add|provide|start|introduce|wish|should have|option)\b",
                                             case=False)]
ui.quotes(own_words(req, "unmet_needs", 5), 5)
ui.verdict("Requests are for <b>more services</b> (laundry, cook, bike service), <b>more cities</b>, <b>a human to talk to</b>, "
           "and <b>more flexible booking</b> — and many come from satisfied customers.", ui.ORANGE)

# PART 7 ----------------------------------------------------------------
ui.section(9, "By service category", "Share of each category's reviews that mention a theme (🟢 the service is named by "
           "the customer; 72% of reviews name none).", ui.BLUE, slug="categories")
cat = f.assign(c=f.service_category.fillna("").str.split(" \\| ")).explode("c")
cat = cat[cat.c != ""]
topcats = cat.c.value_counts().head(8)
neg_rt = rt[rt.record_id.isin(ids) & (rt.theme_kind == "specific") & rt.review_polarity_for_theme.isin(["negative", "both"])]
mx = neg_rt.merge(cat[["record_id", "c"]], on="record_id")
piv = (mx.groupby(["theme", "c"]).record_id.nunique().unstack(fill_value=0)
       .reindex(columns=topcats.index, fill_value=0))
piv = (100 * piv / topcats).round(1)
piv = piv.loc[piv.max(axis=1).sort_values(ascending=False).index].head(10)
piv.columns = [f"{c} ({n:,})" for c, n in topcats.items()]
st.dataframe(piv, width="stretch")
if not piv.empty:
    tcell = piv.stack().idxmax()
    ui.verdict(f"🟡 The strongest pairing: <b>{tcell[0]}</b> appears in {piv.stack().max():.0f}% of "
               f"<b>{tcell[1].split(' (')[0]}</b> reviews (negative mentions).", ui.BLUE)
ui.note("City comparisons are not shown as percentages: only ~1.6% of reviews name a city. Use the City filter to read them.")

# PART 8 ----------------------------------------------------------------
ui.section(10, "Over time", "Share of each quarter's reviews mentioning the biggest complaint themes (%). A change can "
           "reflect who chose to review, not only what happened.", ui.PINK, slug="time")
qt = f.groupby("year_quarter").size()
big = neg_rt.groupby("theme").record_id.nunique().sort_values(ascending=False).head(5).index
tr = (neg_rt[neg_rt.theme.isin(big)].merge(f[["record_id", "year_quarter"]], on="record_id")
      .groupby(["year_quarter", "theme"]).record_id.nunique().unstack(fill_value=0))
tr = (100 * tr.div(qt, axis=0)).round(1).loc[qt[qt >= 300].index.intersection(tr.index)]
st.line_chart(tr, height=320)
ui.verdict("🟡 Reliability complaints rose from about 5% of reviews in 2024 to 7–8% in 2026; refund and "
           "cancellation-fee complaints also rose. Complaints about damage after AC service peak every April–June.", ui.PINK)
ui.note("Quarters with fewer than 300 reviews are hidden.")

# PART 9 ----------------------------------------------------------------
ui.section(11, "What these reviews cannot tell us", "", ui.GREY, slug="cannot")
st.html("<ul style='font-size:.92rem;line-height:1.7;max-width:80ch'>"
        "<li><b>Who booked again.</b> There are no booking or customer IDs; no retention or 90-day repeat rate is claimed.</li>"
        "<li><b>How customers realise they need the next service</b> and whether they remember UC — only about 11 reviews "
        "touch on it.</li>"
        "<li><b>Silent customers</b> — happy or lost — who never write a review.</li>"
        "<li><b>A representative picture</b> — unhappy people post more; 98% are Play Store reviews.</li></ul>")
ui.verdict("🔵 Every pattern here is a lead to check against booking data, not a proven cause.", ui.GREY)
