"""
Urban Company Customer Discovery — Streamlit dashboard
=====================================================
Run from the project folder:      streamlit run app.py

Everything shown comes from the files in final_deliverables/, themes/, evidence_log/ and classified/.
Every insight can be traced to the original customer review (review ID + original file + row).
"""

import os
import re

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # search model is already on this laptop
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

P = Path(__file__).resolve().parent
FD = P / "final_deliverables"
EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

OPP_THEMES = {
    "Money clarity & trust": (["Extra / hidden charges and on-site price escalation", "Refund delayed / money deducted without service",
                               "Cancellation fee charged", "Trust: fraud, cheating or scam"], ["I1"]),
    "Booking reliability": (["Punctuality & schedule reliability (late, no-show, last-minute cancel/reschedule)",
                             "No slots / professionals unavailable"], ["I2", "I3", "I12"]),
    "Problems after the service": (["Appliance damaged or problem came back after service", "Warranty claims"], ["I4"]),
    "Getting help when something goes wrong": (["Cannot reach human customer support / chatbot only", "Complaint ignored or not resolved"], ["I5"]),
    "App & booking-flow friction": (["App bugs, payment or booking flow problems", "Service not available in my city/area"], []),
    "Work quality (negative)": (["Work quality of the job", "Professional skill & training", "Professional behaviour & politeness"], ["I10"]),
}

st.set_page_config(page_title="UC Customer Discovery", page_icon="🔎", layout="wide")


# ---------------------------------------------------------------- data
def read(path, **kw):
    """Read a CSV, or its compressed .csv.gz copy (used in the shareable GitHub version)."""
    path = Path(path)
    return pd.read_csv(path if path.exists() else path.with_name(path.name + ".gz"), **kw)


@st.cache_data(show_spinner="Loading reviews…")
def load():
    m = read(FD / "03_ai_classified_reviews.csv", low_memory=False)
    m["date"] = pd.to_datetime(m["date"])
    m["rating_label"] = m["rating"].map(lambda r: f"{int(r)}★" if pd.notna(r) else "No rating")
    rt = read(P / "themes" / "phase3_review_themes.csv", low_memory=False)
    cl = read(P / "themes" / "phase3_clause_themes.csv", low_memory=False)
    opp = read(FD / "10_opportunity_prioritisation.csv")
    log = read(FD / "11_AI_Evidence_Log.csv")
    val = read(P / "evidence_log" / "phase9_validation_samples.csv")
    themes = read(FD / "04_theme_analysis.csv")
    return m, rt, cl, opp, log, val, themes


@st.cache_resource(show_spinner="Loading search model (first time only)…")
def search_model():
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMB_MODEL, device="cpu")
        emb = np.load(P / "classified" / "cache" / "emb_v3_all.npy")
        return model, emb
    except Exception as exc:  # model or embeddings missing -> keyword search fallback
        return None, str(exc)


m, rt, cl, opp, log, val, themes_tbl = load()
N_ALL = len(m)

# ---------------------------------------------------------------- sidebar filters
st.sidebar.title("🔎 Filters")
st.sidebar.caption("Filters apply to every tab.")
src = st.sidebar.multiselect("Source", sorted(m.source.unique()), default=sorted(m.source.unique()))
ratings = st.sidebar.multiselect("Star rating", ["1★", "2★", "3★", "4★", "5★", "No rating"],
                                 default=["1★", "2★", "3★", "4★", "5★", "No rating"])
dmin, dmax = m.date.min().date(), m.date.max().date()
dr = st.sidebar.date_input("Review date", (dmin, dmax), min_value=dmin, max_value=dmax)
cats_all = sorted(m.service_category.dropna().str.split(" \\| ").explode().unique())
cats = st.sidebar.multiselect("Service category (named in review)", cats_all,
                              help="72% of reviews don't name a service. Leave empty to include all reviews.")
cities_all = sorted(m.city.dropna().str.split(" \\| ").explode().unique())
cities = st.sidebar.multiselect("City (named in review)", cities_all,
                                help="Only ~1.6% of reviews name a city. Leave empty to include all reviews.")

f = m[m.source.isin(src) & m.rating_label.isin(ratings)]
if isinstance(dr, tuple) and len(dr) == 2:
    f = f[(f.date.dt.date >= dr[0]) & (f.date.dt.date <= dr[1])]
if cats:
    f = f[f.service_category.fillna("").apply(lambda s: any(c in s.split(" | ") for c in cats))]
if cities:
    f = f[f.city.fillna("").apply(lambda s: any(c in s.split(" | ") for c in cities))]
ids = set(f.record_id)
st.sidebar.metric("Reviews in current filter", f"{len(f):,}", f"of {N_ALL:,} analysed")

# ---------------------------------------------------------------- keyword search (used when the AI search model is not available)
STOP = set("""a an the is are was were be been being do does did what which who whom how why when where once
    i me my we our you your they them their it its this that these those to of in on at by for with from as and or
    but if so than then there here can could would should will shall may might must about into after before
    customer customers people user users urban company uc service services app please get got any all some""".split())


def _root(w):
    for suf in ("ations", "ation", "ions", "ion", "ings", "ing", "ed", "es", "s", "ly", "ment"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def keyword_search(query, df, k):
    """Rank sentences by how many important query words (and their word families) they contain."""
    words = [w for w in re.findall(r"[a-z\u0900-\u097f]+", query.lower()) if w not in STOP and len(w) > 2]
    roots = list(dict.fromkeys(_root(w) for w in words))
    if not roots:
        return df.head(0)[["sentence", "theme", "record_id"]]
    text = df["sentence"].astype(str).str.lower()
    score = pd.Series(0.0, index=df.index)
    matched = pd.Series("", index=df.index)
    for r in roots:
        hit = text.str.contains(r"\b" + re.escape(r), regex=True, na=False)
        if hit.any():
            weight = np.log(len(df) / (1 + hit.sum()))          # rare words count more
            score += hit * weight
            matched = matched.where(~hit, matched + (", " if True else "") + r)
    res = df.assign(score=score.round(2), matched_words=matched.str.strip(", "))
    res = res[res.score > 0].assign(length=res.sentence.astype(str).str.len())
    return res.sort_values(["score", "length"], ascending=[False, True]).head(k)[
        ["score", "matched_words", "sentence", "theme", "record_id"]]


REVIEW_COLS = ["date", "rating", "source", "full_text", "record_id", "original_file", "original_row", "url"]


def show_reviews(df, n=25, key=""):
    """Original customer reviews with traceable source."""
    if df.empty:
        st.info("No reviews match.")
        return
    n = st.slider("Reviews to show", 5, 200, n, key=f"n_{key}")
    out = df.sort_values("date", ascending=False).head(n)[REVIEW_COLS].copy()
    out["date"] = out["date"].dt.date
    out["source (file:row)"] = out["original_file"] + ":" + out["original_row"].astype("Int64").astype(str)
    st.dataframe(out.drop(columns=["original_file", "original_row"]), width="stretch", hide_index=True,
                 column_config={"full_text": st.column_config.TextColumn("Original review", width="large"),
                                "url": st.column_config.LinkColumn("URL (if source has one)")})


def theme_counts(rt_sub, base_ids):
    s = rt_sub[rt_sub.record_id.isin(base_ids) & (rt_sub.theme_kind == "specific")]
    g = s.groupby("theme").agg(reviews=("record_id", "nunique"),
                               positive=("review_polarity_for_theme", lambda x: x.isin(["positive", "both"]).sum()),
                               negative=("review_polarity_for_theme", lambda x: x.isin(["negative", "both"]).sum()))
    g["% of filtered reviews"] = (100 * g.reviews / max(1, len(base_ids))).round(1)
    return g.sort_values("reviews", ascending=False)


# ---------------------------------------------------------------- tabs
st.title("Urban Company — Customer Discovery Engine")
st.caption("Built from public reviews (India). 🟢 direct evidence = customer's explicit words / star rating · "
           "🟡 indirect = AI-inferred or association · 🔵 hypothesis = untested cause. "
           "Reviews do **not** show who booked again — no retention rates are claimed.")
tabs = st.tabs(["Overview", "Themes", "Positive vs negative", "Return / not return", "Alternatives",
                "Opportunities", "Evidence log", "Search", "Report"])

# ---- Overview
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Reviews analysed", f"{N_ALL:,}")
    c[1].metric("In current filter", f"{len(f):,}")
    c[2].metric("Positive experience 🟢", f"{100 * f.seg_positive.mean():.0f}%", help="4-5★ (text model if no rating)")
    c[3].metric("Negative experience 🟢", f"{100 * f.seg_negative.mean():.0f}%", help="1-2★ (text model if no rating)")
    c[4].metric("Too short to classify", f"{100 * (f.evidence == 'insufficient').mean():.0f}%")
    st.warning("Unhappy customers post more: 46% of reviews are 1★ and 98% come from the Play Store. "
               "Counts show what people **write**, not how many customers are affected.")
    a, b = st.columns(2)
    with a:
        st.subheader("Reviews per quarter")
        q = f.groupby(["year_quarter"]).agg(positive=("seg_positive", "sum"), negative=("seg_negative", "sum"))
        st.bar_chart(q)
    with b:
        st.subheader("Top customer themes (in filter)")
        tc = theme_counts(rt, ids).head(10)
        st.bar_chart(tc[["positive", "negative"]], horizontal=True)
    st.subheader("Sources")
    st.dataframe(f.source.value_counts().rename("reviews"), width="stretch")

# ---- Themes
with tabs[1]:
    st.subheader("Customer themes 🟡 (clauses matched to themes by meaning)")
    tc = theme_counts(rt, ids)
    st.dataframe(tc, width="stretch")
    th = st.selectbox("Explore a theme", tc.index.tolist())
    sub = rt[(rt.theme == th) & rt.record_id.isin(ids)]
    t_ids = set(sub.record_id)
    c = st.columns(3)
    c[0].metric("Unique reviews", f"{len(t_ids):,}")
    c[1].metric("Positive mentions", int(sub.review_polarity_for_theme.isin(["positive", "both"]).sum()))
    c[2].metric("Negative mentions", int(sub.review_polarity_for_theme.isin(["negative", "both"]).sum()))
    x, y = st.columns(2)
    with x:
        st.caption("Share of each quarter's reviews (%)")
        qt = f.groupby("year_quarter").size()
        st.line_chart((f[f.record_id.isin(t_ids)].groupby("year_quarter").size() / qt * 100).fillna(0))
    with y:
        st.caption("Service categories named (🟢)")
        st.dataframe(f[f.record_id.isin(t_ids)].service_category.fillna("Not stated").str.split(" \\| ").explode()
                     .value_counts().rename("reviews"), width="stretch")
    st.markdown("**Evidence — the exact customer clauses matched to this theme**")
    pol = st.radio("Show", ["negative", "positive", "all"], horizontal=True, key="thpol")
    ev = cl[(cl.theme == th) & cl.record_id.isin(ids)]
    if pol != "all":
        ev = ev[ev.mention_polarity == pol]
    st.dataframe(ev.sort_values("similarity", ascending=False)[["sentence", "mention_polarity", "similarity", "record_id"]].head(100),
                 width="stretch", hide_index=True)
    st.markdown("**Full original reviews**")
    show_reviews(f[f.record_id.isin(set(ev.record_id))], key="th")

# ---- Positive vs negative
with tabs[2]:
    st.subheader("What positive vs negative reviewers talk about")
    pos_ids = set(f[f.seg_positive == True].record_id)  # noqa: E712
    neg_ids = set(f[f.seg_negative == True].record_id)  # noqa: E712
    comp = pd.DataFrame({"% of positive reviews": theme_counts(rt, pos_ids)["% of filtered reviews"],
                         "% of negative reviews": theme_counts(rt, neg_ids)["% of filtered reviews"]}).fillna(0)
    st.bar_chart(comp.sort_values("% of negative reviews"), horizontal=True, height=600)
    st.info("🟡 Pattern: praise centres on the professional and the work; complaints centre on scheduling, money, "
            "support and after-service. 🔵 Whether this explains rebooking is a hypothesis.")
    side = st.radio("Read reviews from", ["Positive (4-5★)", "Negative (1-2★)"], horizontal=True)
    th2 = st.selectbox("…mentioning theme", ["(any)"] + comp.index.tolist(), key="pvn")
    base = f[f.seg_positive == True] if side.startswith("Pos") else f[f.seg_negative == True]  # noqa: E712
    if th2 != "(any)":
        base = base[base.record_id.isin(set(rt[rt.theme == th2].record_id))]
    show_reviews(base, key="pvn")

# ---- Return / not return
with tabs[3]:
    st.subheader("Reasons for returning and not returning")
    st.error("Reviews don't show who actually booked again. These are **statements**. "
             "Validation found the explicit 'will return' flag is **unreliable inside 1-2★ reviews** (Evidence Log I7).")
    ri = f.return_intent.value_counts().rename("reviews").to_frame()
    ri["basis"] = ri.index.map({"will_return_explicit": "🟢 explicit wording", "wont_return_explicit": "🟢 explicit wording",
                                "will_return_implied": "🟡 AI-inferred", "wont_return_implied": "🟡 AI-inferred", "no_signal": "—"})
    ri["% of filtered"] = (100 * ri.reviews / max(1, len(f))).round(1)
    st.dataframe(ri, width="stretch")
    a, b = st.columns(2)
    for col, label, intents, field in [
            (a, "Reasons to return", ["will_return_explicit", "will_return_implied"], "reasons_to_return"),
            (b, "Reasons not to return", ["wont_return_explicit", "wont_return_implied"], "reasons_not_to_return")]:
        with col:
            st.markdown(f"**{label} — themes in these reviews**")
            g = f[f.return_intent.isin(intents)]
            if label == "Reasons to return":
                g = g[(g.rating >= 4) | g.rating.isna()]   # drop unreliable 1-2★ 'will return'
            st.dataframe(theme_counts(rt, set(g.record_id)).head(12)[["reviews", "% of filtered reviews"]], width="stretch")
    which = st.radio("Read the customer's own words", ["Not returning", "Returning"], horizontal=True)
    if which == "Returning":
        g = f[f.return_intent.isin(["will_return_explicit", "will_return_implied"]) & ((f.rating >= 4) | f.rating.isna())]
        st.dataframe(g[["reasons_to_return", "return_intent", "rating", "record_id"]].head(200), width="stretch", hide_index=True)
    else:
        g = f[f.return_intent.isin(["wont_return_explicit", "wont_return_implied"])]
        st.dataframe(g[["reasons_not_to_return", "return_intent", "rating", "record_id"]].head(200), width="stretch", hide_index=True)
    st.markdown("**Explicit repeat customers 🟢** (say they've used UC for a long time / regularly)")
    rep = f[f.seg_repeat_usage == True]  # noqa: E712
    c = st.columns(3)
    c[0].metric("Repeat customers (self-described)", len(rep))
    c[1].metric("…of whom gave 1-2★", f"{100 * (rep.rating <= 2).sum() / max(1, rep.rating.notna().sum()):.0f}%")
    c[2].metric("…say service got worse", int(rep.says_got_worse_over_time.sum()))
    show_reviews(rep, key="rep")

# ---- Alternatives
with tabs[4]:
    st.subheader("Alternatives outside Urban Company 🟢 (named in reviews)")
    al = f[f.seg_alternatives == True]  # noqa: E712
    ex = al.assign(t=al.alternative_types.fillna("").str.split(" \\| ")).explode("t")
    st.dataframe(pd.crosstab(ex.t, ex.alternative_direction), width="stretch")
    named = al.alternatives.str.lower().str.extractall(
        r"\b(snabbit|pronto|no ?broker\w*|just ?dial|housejoy|yes ?madam|sulekha|lg|samsung|ifb|voltas|daikin|kent|aquaguard)\b")[0]
    st.bar_chart(named.str.replace(" ", "").value_counts())
    st.caption("Direction is a rule-based reading of the wording (wrong ~1 in 8 in validation).")
    d = st.selectbox("Direction", ["(any)"] + sorted(al.alternative_direction.dropna().unique()))
    if d != "(any)":
        al = al[al.alternative_direction == d]
    st.dataframe(al[["alternatives", "alternative_direction", "rating", "record_id"]], width="stretch", hide_index=True)
    show_reviews(al, key="alt")

# ---- Opportunities
with tabs[5]:
    st.subheader("Opportunity areas (prioritised)")
    st.warning("🔵 None of these is shown to increase 90-day repeat bookings — that needs booking data and an experiment.")
    st.dataframe(opp.drop(columns=["note"]), width="stretch", hide_index=True)
    o = st.selectbox("See the evidence for", list(OPP_THEMES))
    o_themes, o_ins = OPP_THEMES[o]
    sub = rt[rt.theme.isin(o_themes) & rt.review_polarity_for_theme.isin(["negative", "both"]) & rt.record_id.isin(ids)]
    o_ids = set(sub.record_id)
    s = f[f.record_id.isin(o_ids)]
    c = st.columns(3)
    c[0].metric("Supporting reviews (in filter)", f"{len(o_ids):,}")
    c[1].metric("Explicitly say won't return 🟢", f"{100 * (s.return_intent == 'wont_return_explicit').mean():.1f}%",
                help=f"All filtered reviews: {100 * (f.return_intent == 'wont_return_explicit').mean():.1f}%")
    c[2].metric("Prefer / switched to alternative 🟢",
                f"{100 * (s.alternative_direction == 'prefers / switched to the alternative').mean():.1f}%",
                help=f"All filtered reviews: {100 * (f.alternative_direction == 'prefers / switched to the alternative').mean():.1f}%")
    st.markdown("**Themes included:** " + " · ".join(o_themes))
    for iid in o_ins:
        row = log[log["Insight ID"] == iid].iloc[0]
        with st.expander(f"Evidence Log {iid} — validated customer evidence", expanded=True):
            st.markdown(f"**AI finding:** {row['AI finding']}")
            st.markdown("**Customer quotes (verified against raw CSV):**\n\n" + row["Original customer evidence"].replace("\n", "\n\n"))
            st.caption(row["Review ID / source URL"])
            st.markdown(f"**Validation:** {row['Validation']}")
            st.markdown(f"**Confidence:** {row['Confidence']}")
    st.markdown("**Original reviews behind this opportunity**")
    show_reviews(s, key="opp")

# ---- Evidence log
with tabs[6]:
    st.subheader("AI Evidence Log")
    st.dataframe(log[["Insight ID", "AI finding", "Supporting review count", "Evidence type", "Confidence"]],
                 width="stretch", hide_index=True)
    iid = st.selectbox("Open insight", log["Insight ID"].tolist())
    row = log[log["Insight ID"] == iid].iloc[0]
    for k in ["Research question", "Analysis prompt", "Dataset/source", "AI finding", "Original customer evidence",
              "Review ID / source URL", "Supporting review count", "Evidence type", "Validation", "Bias/limitation", "Confidence"]:
        st.markdown(f"**{k}:** {str(row[k]).replace(chr(10), '  ' + chr(10))}")
    st.markdown("**Validation samples — original reviews read by hand (supporting and contradicting)**")
    st.dataframe(val[val.insight_id == iid][["sample_type", "verdict", "rating", "original_text", "record_id", "file", "row"]],
                 width="stretch", hide_index=True,
                 column_config={"original_text": st.column_config.TextColumn("Original review", width="large")})

# ---- Search
with tabs[7]:
    st.subheader("Search customer feedback in plain language")
    st.caption("Finds sentences with similar MEANING (multilingual model, runs offline). Respects the sidebar filters.")
    qtext = st.text_input("What do you want to find?", placeholder="e.g. professional did not come on time and no one informed me")
    k = st.slider("Results", 10, 100, 25)
    if qtext:
        model, emb = search_model()
        cand = cl.record_id.isin(ids).values
        if model is not None:
            qv = model.encode([qtext], normalize_embeddings=True)[0]
            idx = np.where(cand)[0]
            sims = emb[idx] @ qv
            top = idx[np.argsort(-sims)[:k]]
            res = cl.iloc[top][["sentence", "theme", "record_id"]].copy()
            res.insert(0, "similarity", np.sort(-sims)[:k] * -1)
        else:
            st.info("Using smart keyword search here (meaning-based AI search runs on the local laptop version). "
                    "Tip: short phrases work best, e.g. 'expected follow up after service'.")
            res = keyword_search(qtext, cl[cand], k)
            if res.empty:
                st.warning("No customer sentences contain these words. Try different or fewer words.")
        st.dataframe(res, width="stretch", hide_index=True)
        st.markdown("**Full original reviews for these results**")
        show_reviews(f[f.record_id.isin(set(res.record_id))], n=k, key="search")

# ---- Report
with tabs[8]:
    st.markdown((FD / "12_final_discovery_report.md").read_text())
