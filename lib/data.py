"""Loads the analysed data once, applies the sidebar filters, and provides search.

Reads plain .csv files, or the compressed .csv.gz copies used in the online (GitHub) version.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
FD = ROOT / "final_deliverables"
EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SOURCE_NAME = {"playstore": "Play Store", "appstore": "App Store", "trustpilot": "Trustpilot",
               "consumercomplaints": "ConsumerComplaints", "reddit_post": "Reddit post",
               "reddit_comment": "Reddit comment", "youtube_comment": "YouTube comment",
               "uc_data_csv": "uc_data.csv"}
UNVERIFIED = {"uc_data_csv"}   # reviews from the owner's additional file (kept separate only for the GitHub upload)

# Opportunity areas -> Phase 3 themes (negative mentions) and Evidence Log insights
OPPS = {
    "Money clarity & trust": {
        "themes": ["Extra / hidden charges and on-site price escalation", "Refund delayed / money deducted without service",
                   "Cancellation fee charged", "Trust: fraud, cheating or scam"],
        "insights": ["I1"],
        "problem": "Customers can't predict or understand what they'll pay, and when money goes wrong (refunds, "
                   "cancellation fees) they can't see what is happening — which turns into a belief that UC is 'cheating'.",
        "experience": "Final bill higher than the booking price (visit fee + service charge + add-ons); charges for no "
                      "work done; cancellation fees even when UC cancelled; refunds late, partial or missing.",
        "direction": "Show every possible charge before booking; the customer approves any on-site extra in the app before "
                     "work starts; a live refund / dispute status.",
        "confidence": "High (problem) · Medium (link to rebooking)",
        "limits": "Mixes price LEVEL (out of scope) with price CLARITY; 'fraud' can be emotional language; association, "
                  "not cause; one non-India review leaked in.",
    },
    "Booking reliability": {
        "themes": ["Punctuality & schedule reliability (late, no-show, last-minute cancel/reschedule)",
                   "No slots / professionals unavailable"],
        "insights": ["I2", "I3", "I12"],
        "problem": "Customers book a slot and can't rely on the professional arriving at that time.",
        "experience": "Late arrivals, no-shows, last-minute cancel/reschedule (often only by message), repeated "
                      "rescheduling, no slots — especially InstaHelp, but core categories too.",
        "direction": "Early, honest alerts when a booking is at risk; let the customer choose (new slot / cancel free) "
                     "instead of being rescheduled; realistic availability when picking a slot.",
        "confidence": "High (problem) · Medium (product influence — root cause is operations)",
        "limits": "InstaHelp (excluded from the 90-day cohort) is the largest category; some reschedules may be "
                  "customer-initiated; 'won't return' here is mostly AI-inferred.",
    },
    "Problems after the service": {
        "themes": ["Appliance damaged or problem came back after service", "Warranty claims"],
        "insights": ["I4"],
        "problem": "The appliance or problem is worse, or comes back, after the service — and the warranty path doesn't fix it.",
        "experience": "AC stops cooling or gets damaged after servicing, leaks after cleaning, the same fault recurs, "
                      "warranty claims refused or expire while waiting.",
        "direction": "A check-in a few days after the service; each booking's warranty visible and claimable in one "
                     "step, with status.",
        "confidence": "Medium",
        "limits": "63% AC and seasonal; pre-existing faults can't be verified; ~6% false matches; the switching link "
                  "rests on ~33 reviews.",
    },
    "Getting help when something goes wrong": {
        "themes": ["Cannot reach human customer support / chatbot only", "Complaint ignored or not resolved"],
        "insights": ["I5"],
        "problem": "When something fails, customers can't reach a person and complaints go unanswered.",
        "experience": "No phone number, chatbot only, tickets marked 'resolved' when they aren't, no reply after "
                      "repeated complaints.",
        "direction": "A visible path from 'I have a problem' to resolution, with status and expected time; a route to "
                     "a person when automation fails.",
        "confidence": "High (problem) · Medium (independent influence — overlaps with the others)",
        "limits": "Support staffing is partly an operations/cost decision; happy customers rarely post about support.",
    },
    "App & booking-flow friction": {
        "themes": ["App bugs, payment or booking flow problems", "Service not available in my city/area"],
        "insights": [],
        "problem": "The app gets in the way of booking or paying.",
        "experience": "Bugs, location errors, payment options removed, minimum-order surprises.",
        "direction": "Remove the blockers customers hit when trying to book again.",
        "confidence": "Medium-low",
        "limits": "This theme is noisier (mixes general 'bad app' complaints); some rules are business policy.",
    },
    "Work quality (negative)": {
        "themes": ["Work quality of the job", "Professional skill & training", "Professional behaviour & politeness"],
        "insights": ["I10"],
        "problem": "The job itself is poor or incomplete.",
        "experience": "Cleaning not done properly, job left incomplete, professional refused the work.",
        "direction": "Mostly professional training/management — outside the constraints. Only expectation-setting "
                     "(what is and isn't included) is in scope.",
        "confidence": "Low (product influence)",
        "limits": "Negative side of these themes is noisy in validation; most praise is about these same themes.",
    },
}


def read(path: Path, **kw) -> pd.DataFrame:
    path = Path(path)
    return pd.read_csv(path if path.exists() else path.with_name(path.name + ".gz"), **kw)


@st.cache_data(show_spinner="Loading the evidence…")
def load() -> dict:
    m = read(FD / "03_ai_classified_reviews.csv", low_memory=False)
    m["date"] = pd.to_datetime(m["date"])
    m["rating_label"] = m["rating"].map(lambda r: f"{int(r)}★" if pd.notna(r) else "No rating")
    m["source_name"] = m["source"].map(SOURCE_NAME).fillna(m["source"])
    d = {
        "m": m,
        "rt": read(ROOT / "themes" / "phase3_review_themes.csv", low_memory=False),
        "cl": read(ROOT / "themes" / "phase3_clause_themes.csv", low_memory=False),
        "opp": read(FD / "10_opportunity_prioritisation.csv"),
        "log": read(FD / "11_AI_Evidence_Log.csv"),
        "val": read(ROOT / "evidence_log" / "phase9_validation_samples.csv"),
        "funnel": read(FD / "01b_data_funnel.csv"),
        "inventory": read(FD / "01_dataset_inventory.csv"),
        "unmet": read(FD / "05b_unmet_needs_by_type.csv"),
    }
    B = ROOT / "bias"
    if (B / "bias_summary.json").exists():
        import json
        d["bias"] = {"summary": json.loads((B / "bias_summary.json").read_text()),
                     "stars": read(B / "star_mix_written_vs_all_ratings.csv"),
                     "themes": read(B / "themes_raw_vs_bias_adjusted.csv"),
                     "quiet": read(B / "quiet_leaver_signals.csv")}
    return d


def stamp(m: pd.DataFrame) -> str:
    return (f"Data version 1.2 — {len(m):,} Urban Company (India) reviews from {m.source.nunique()} sources, "
            f"{m.date.min():%b %Y} to {m.date.max():%b %Y} · phone numbers and emails removed · "
            f"reviews show what people wrote, not who booked again.")


# ---------------------------------------------------------------- filters (sidebar, every page)
def render_filters(m: pd.DataFrame) -> None:
    st.html("<div style='font-size:.66rem;font-weight:800;letter-spacing:.16em;color:#8a8a8a;"
            "margin:1.2rem 0 .3rem'>FILTERS</div>")
    srcs = sorted(m.source_name.unique())
    st.multiselect("Source", srcs, default=srcs, key="f_src")
    rl = ["1★", "2★", "3★", "4★", "5★", "No rating"]
    st.multiselect("Star rating", rl, default=rl, key="f_rating")
    dmin, dmax = m.date.min().date(), m.date.max().date()
    st.date_input("Review date", (dmin, dmax), min_value=dmin, max_value=dmax, key="f_date")
    cats = sorted(m.service_category.dropna().str.split(" \\| ").explode().unique())
    st.multiselect("Service category", cats, key="f_cat", help="72% of reviews don't name a service.")
    cities = sorted(m.city.dropna().str.split(" \\| ").explode().unique())
    st.multiselect("City", cities, key="f_city", help="Only ~1.6% of reviews name a city.")


def filtered(m: pd.DataFrame) -> pd.DataFrame:
    s = st.session_state
    f = m
    if s.get("f_src"):
        f = f[f.source_name.isin(s["f_src"])]
    if s.get("f_rating") is not None:
        f = f[f.rating_label.isin(s["f_rating"])]
    dr = s.get("f_date")
    if isinstance(dr, (tuple, list)) and len(dr) == 2:
        full = (dr[0] <= m.date.min().date()) and (dr[1] >= m.date.max().date())
        in_range = (f.date.dt.date >= dr[0]) & (f.date.dt.date <= dr[1])
        f = f[in_range | (f.date.isna() & full)]          # undated rows stay unless a date range is chosen
    if s.get("f_cat"):
        f = f[f.service_category.fillna("").apply(lambda x: any(c in x.split(" | ") for c in s["f_cat"]))]
    if s.get("f_city"):
        f = f[f.city.fillna("").apply(lambda x: any(c in x.split(" | ") for c in s["f_city"]))]
    return f


def is_filtered(m, f) -> bool:
    return len(f) != len(m)


# ---------------------------------------------------------------- evidence helpers
def cite(row) -> str:
    r = f"{int(row['rating'])}★" if pd.notna(row.get("rating")) else "no rating"
    return f"{r} · {SOURCE_NAME.get(row['source'], row['source'])} · {row['record_id']}"


def theme_counts(rt: pd.DataFrame, ids: set) -> pd.DataFrame:
    s = rt[rt.record_id.isin(ids) & (rt.theme_kind == "specific")]
    g = s.groupby("theme").agg(reviews=("record_id", "nunique"),
                               positive=("review_polarity_for_theme", lambda x: x.isin(["positive", "both"]).sum()),
                               negative=("review_polarity_for_theme", lambda x: x.isin(["negative", "both"]).sum()))
    g["pct"] = (100 * g.reviews / max(1, len(ids))).round(1)
    return g.sort_values("reviews", ascending=False)


def theme_quotes(cl, m, themes, ids, polarity="negative", n=3, seed=1):
    """Customer clauses for these themes (closest matches first), with citations."""
    x = cl[cl.theme.isin(themes) & cl.record_id.isin(ids) & (cl.similarity >= 0.72)]
    if polarity:
        x = x[x.mention_polarity == polarity]
    x = x[x.sentence.astype(str).str.split().str.len().between(6, 35)]
    if x.empty:
        return []
    x = x.sample(min(len(x), n * 3), random_state=seed).sort_values("similarity", ascending=False).head(n)
    mm = m.set_index("record_id")
    return [(s, cite({**mm.loc[r][["rating", "source"]].to_dict(), "record_id": r})) for s, r in zip(x.sentence, x.record_id)]


def review_table(df: pd.DataFrame, n: int = 50, key: str = "") -> None:
    if df.empty:
        st.info("No reviews match the current filters.")
        return
    out = df.sort_values("date", ascending=False).head(n).copy()
    out["date"] = out["date"].dt.date
    out["Source (file : row)"] = out["original_file"].astype(str) + " : " + out["original_row"].astype("Int64").astype(str)
    st.dataframe(out[["date", "rating", "source_name", "full_text", "record_id", "Source (file : row)", "url"]],
                 width="stretch", hide_index=True, key=f"tbl_{key}",
                 column_config={"full_text": st.column_config.TextColumn("Original review", width="large"),
                                "source_name": "Source", "url": st.column_config.LinkColumn("URL (if any)")})
    st.caption(f"Showing {min(n, len(df)):,} of {len(df):,} reviews, newest first.")


# ---------------------------------------------------------------- search
@st.cache_resource(show_spinner="Loading the search model (first time only)…")
def search_model():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from sentence_transformers import SentenceTransformer
        emb = np.load(ROOT / "classified" / "cache" / "emb_v3_all.npy")
        return SentenceTransformer(EMB_MODEL, device="cpu"), emb
    except Exception:
        return None, None


STOP = set("""a an the is are was were be been being do does did what which who whom how why when where once
    i me my we our you your they them their it its this that these those to of in on at by for with from as and or
    but if so than then there here can could would should will shall may might must about into after before
    customer customers people user users urban company uc service services app please get got any all some tell
    show find say says said""".split())


def _root(w):
    for suf in ("ations", "ation", "ions", "ion", "ings", "ing", "ed", "es", "s", "ly", "ment"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def keyword_search(query: str, df: pd.DataFrame, k: int) -> pd.DataFrame:
    words = [w for w in re.findall(r"[a-zऀ-ॿ]+", query.lower()) if w not in STOP and len(w) > 2]
    roots = list(dict.fromkeys(_root(w) for w in words))
    if not roots:
        return df.head(0).assign(score=[])
    text = df["sentence"].astype(str).str.lower()
    score = pd.Series(0.0, index=df.index)
    for r in roots:
        hit = text.str.contains(r"\b" + re.escape(r), regex=True, na=False)
        if hit.any():
            score += hit * np.log(len(df) / (1 + hit.sum()))
    res = df.assign(score=score.round(2))
    res = res[res.score > 0].assign(length=res.sentence.astype(str).str.len())
    return res.sort_values(["score", "length"], ascending=[False, True]).head(k)


CANNOT = re.compile(r"\b(repeat (booking )?rate|retention|churn|how many (customers|people|users)|what (percent|percentage|share)"
                    r"|% of customers|conversion|ltv|lifetime value|booked again within|90[- ]day)\b", re.I)


def cannot_answer(query: str):
    """Questions that need booking data, not reviews."""
    if CANNOT.search(query or ""):
        return ("Reviews can't answer this. They don't show who booked again, so no repeat rate, retention, churn or "
                "customer-count figure can come from them — that needs booking data. Below is only what reviewers "
                "wrote on the topic.")
    return None


def search(query: str, cl: pd.DataFrame, ids: set, k: int = 30):
    """Returns (results, method). Meaning-based where the model is on this machine, else smart keywords."""
    cand = cl.record_id.isin(ids).values
    model, emb = search_model()
    if model is not None and emb is not None and len(emb) == len(cl):
        idx = np.where(cand)[0]
        qv = model.encode([query], normalize_embeddings=True)[0]
        sims = emb[idx] @ qv
        order = np.argsort(-sims)[:k]
        res = cl.iloc[idx[order]].copy()
        res["score"] = sims[order].round(3)
        return res, "meaning"
    return keyword_search(query, cl[cand], k), "keywords"
