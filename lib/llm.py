"""AI answers for the Ask page (Mistral or Claude), grounded ONLY in retrieved customer evidence.

Flow:  question -> Claude writes short search phrases -> engine retrieves matching customer sentences (+ real counts
computed by code) -> Claude writes the answer citing evidence as [E#] -> code checks every quote is real.

Keys are read from environment variables, Streamlit Secrets, or the project's .env file — never written in code:
  MISTRAL_API_KEY (used first if present) or ANTHROPIC_API_KEY. Set LLM_PROVIDER=anthropic|mistral to force one.
Without a key the Ask page falls back to showing evidence only.
"""

from __future__ import annotations

import json
import os
import re

import pandas as pd
import streamlit as st

from lib import data

MODEL = "claude-haiku-5-5"                      # Anthropic
MISTRAL_ANSWER_MODEL = "mistral-medium-latest"  # Mistral: writes the answer
MISTRAL_FAST_MODEL = "mistral-small-latest"     # Mistral: search phrases
MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"
MAX_AI_ANSWERS_PER_SESSION = 20      # protects the API bill on a shared link
N_EVIDENCE = 60

SYSTEM = """You are a customer-research analyst for Urban Company (India home services). You answer questions using ONLY
the numbered customer evidence and the computed counts you are given — public reviews, mostly from the Play Store.

Rules:
- Every claim must be supported by the evidence. Cite it like [E3] or [E3, E17]. Never use outside knowledge.
- Use numbers ONLY from the "Computed counts" block (they come from the full dataset). Do not count the evidence
  yourself and present it as a dataset figure; you may say "several of the retrieved reviews".
- When you quote a customer, copy the words exactly from the evidence, inside double quotes, then cite it.
- Reviews show what people WROTE, not what they did. Never state a retention, repeat-booking or churn rate, and never
  treat a positive review as a returning customer or a negative review as churn.
- Distinguish what customers say explicitly from what you are inferring ("this suggests…").
- If the evidence does not answer the question, say so plainly and say what data would be needed.
- Reviews skew negative (46% are 1-star); mention this when it matters.

Format (Markdown):
**Short answer** — 2-3 sentences.
**What customers say** — 3-6 bullet points, each a reason/pattern in bold, then a one-line explanation, a count from the
computed counts where available, and 1-2 exact quotes with citations.
**What this can't tell us** — 1-2 short bullets.
Keep it under about 350 words."""


def secret(name: str) -> str | None:
    val = os.environ.get(name)
    if not val:
        try:
            val = st.secrets.get(name)
        except Exception:
            val = None
    if not val:
        env = data.ROOT / ".env"
        if env.exists():
            for line in env.read_text().splitlines():
                if line.strip().startswith(name + "="):
                    val = line.split("=", 1)[1].strip().strip("'\"")
    return val or None


def provider() -> str | None:
    forced = (secret("LLM_PROVIDER") or "").lower()
    if forced in ("mistral", "anthropic") and secret(f"{forced.upper()}_API_KEY"):
        return forced
    if secret("MISTRAL_API_KEY"):
        return "mistral"
    if secret("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def label() -> str:
    return {"mistral": f"Mistral ({MISTRAL_ANSWER_MODEL})", "anthropic": f"Claude ({MODEL})"}.get(provider(), "none")


@st.cache_resource
def _anthropic():
    import anthropic
    return anthropic.Anthropic(api_key=secret("ANTHROPIC_API_KEY"))


def client():
    """Truthy when an AI provider is configured."""
    return provider()


def _mistral(payload: dict, stream: bool = False):
    import requests
    r = requests.post(MISTRAL_URL, json={**payload, "stream": stream}, stream=stream, timeout=120,
                      headers={"Authorization": f"Bearer {secret('MISTRAL_API_KEY')}", "Content-Type": "application/json"})
    r.raise_for_status()
    return r


EXPAND_SYSTEM = ("Turn the user's question about Urban Company customer reviews into 3-5 short search phrases (3-8 words "
                 "each) written the way customers write reviews, covering the different sides of the question "
                 "(e.g. both reasons to return and reasons not to). Include Hinglish phrasing if the question is Hinglish. "
                 'Reply with JSON only: {"phrases": ["...", "..."]}')


def expand(question: str) -> list[str]:
    """Ask the AI for short search phrases (customers' own vocabulary), so retrieval matches meaning, not filler words."""
    try:
        if provider() == "mistral":
            r = _mistral({"model": MISTRAL_FAST_MODEL, "temperature": 0.2, "max_tokens": 300,
                          "response_format": {"type": "json_object"},
                          "messages": [{"role": "system", "content": EXPAND_SYSTEM},
                                       {"role": "user", "content": question}]})
            text = r.json()["choices"][0]["message"]["content"]
        else:
            r = _anthropic().messages.create(
                model=MODEL, max_tokens=1024, output_config={
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": {
                        "type": "object", "properties": {"phrases": {"type": "array", "items": {"type": "string"}}},
                        "required": ["phrases"], "additionalProperties": False}}},
                system=EXPAND_SYSTEM, messages=[{"role": "user", "content": question}])
            if r.stop_reason in ("refusal", "max_tokens"):
                return [question]
            text = next((b.text for b in r.content if b.type == "text"), "{}")
        phrases = [p for p in json.loads(text).get("phrases", []) if isinstance(p, str) and p.strip()][:5]
        return phrases or [question]
    except Exception:
        return [question]


def gather(question: str, phrases: list[str], cl: pd.DataFrame, m: pd.DataFrame, rt: pd.DataFrame, ids: set):
    """Retrieve evidence for every phrase, keep at most 2 sentences per review, and compute real counts."""
    parts = []
    for i, p in enumerate([question] + phrases):
        res, method = data.search(p, cl, ids, k=40)
        if method == "meaning":
            res = res[res.score >= 0.40]
        parts.append(res.assign(phrase_rank=i))
    ev = pd.concat(parts) if parts else cl.head(0)
    if ev.empty:
        return ev, {}
    ev = (ev.sort_values("score", ascending=False).drop_duplicates(["record_id", "sentence"])
          .groupby("record_id").head(2))
    # round-robin across phrases so every side of the question is represented
    ev = ev.assign(r=ev.groupby("phrase_rank").cumcount()).sort_values(["r", "phrase_rank"]).head(N_EVIDENCE)
    ev = ev.merge(m[["record_id", "rating", "source", "date", "full_text", "original_file", "original_row", "url"]],
                  on="record_id", how="left").reset_index(drop=True)
    ev["eid"] = [f"E{i + 1}" for i in range(len(ev))]
    # counts computed by code over the whole (filtered) dataset, for the themes the evidence touches
    themes = [t for t in ev.theme.value_counts().index if t != "Unassigned"][:8]
    sub = rt[rt.record_id.isin(ids) & rt.theme.isin(themes)]
    counts = {t: {"reviews": int(g.record_id.nunique()),
                  "negative": int(g.review_polarity_for_theme.isin(["negative", "both"]).sum()),
                  "positive": int(g.review_polarity_for_theme.isin(["positive", "both"]).sum())}
              for t, g in sub.groupby("theme")}
    stats = {"reviews_in_scope": len(ids), "themes": counts,
             "explicit_wont_return_reviews": int((m[m.record_id.isin(ids)].return_intent == "wont_return_explicit").sum()),
             "explicit_will_return_reviews_4_5_star": int(((m.record_id.isin(ids)) & (m.return_intent == "will_return_explicit")
                                                           & (m.rating >= 4)).sum())}
    return ev, stats


def prompt(question: str, ev: pd.DataFrame, stats: dict) -> str:
    lines = []
    for r in ev.itertuples():
        star = f"{int(r.rating)}★" if pd.notna(r.rating) else "no rating"
        ctx = str(r.full_text)[:260].replace("\n", " ")
        lines.append(f"[{r.eid}] ({star}, {r.source}, theme: {r.theme}) \"{r.sentence}\"  | review context: {ctx}")
    c = ["Computed counts (whole dataset in the current filter; reviews can belong to several themes):",
         f"- Reviews in scope: {stats['reviews_in_scope']:,}",
         f"- Reviews explicitly saying they won't use UC again: {stats['explicit_wont_return_reviews']:,}",
         f"- 4-5★ reviews explicitly saying they will use UC again / recommend: {stats['explicit_will_return_reviews_4_5_star']:,}"]
    c += [f"- Theme '{t}': {v['reviews']:,} reviews ({v['negative']:,} negative, {v['positive']:,} positive mentions)"
          for t, v in stats["themes"].items()]
    return (f"Question: {question}\n\n" + "\n".join(c) + "\n\nCustomer evidence:\n" + "\n".join(lines))


def stream_answer(question: str, ev: pd.DataFrame, stats: dict):
    """Yields answer text as it is written."""
    user = prompt(question, ev, stats)
    if provider() == "mistral":
        r = _mistral({"model": MISTRAL_ANSWER_MODEL, "temperature": 0.2, "max_tokens": 1500,
                      "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]},
                     stream=True)
        finish = None
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            choice = json.loads(chunk)["choices"][0]
            piece = (choice.get("delta") or {}).get("content")
            if piece:
                yield piece
            finish = choice.get("finish_reason") or finish
        if finish == "length":
            yield "\n\n_(Answer cut short.)_"
        return
    with _anthropic().messages.stream(
            model=MODEL, max_tokens=4000, output_config={"effort": "low"}, system=SYSTEM,
            messages=[{"role": "user", "content": user}]) as s:
        for text in s.text_stream:
            yield text
        final = s.get_final_message()
        if final.stop_reason == "refusal":
            yield "\n\n_The model declined to answer this question._"
        elif final.stop_reason == "max_tokens":
            yield "\n\n_(Answer cut short.)_"


def check(answer: str, ev: pd.DataFrame) -> dict:
    """Which evidence was cited, and is every quoted phrase really in the evidence?"""
    cited = sorted(set(re.findall(r"\bE(\d+)\b", answer)), key=int)
    cited_ids = [f"E{c}" for c in cited if int(c) <= len(ev)]
    pool = " ".join(ev.sentence.astype(str).str.lower()) + " " + " ".join(ev.full_text.astype(str).str.lower())
    pool = re.sub(r"\s+", " ", pool)
    quotes = [q for q in re.findall(r"[\"“]([^\"”]{12,})[\"”]", answer)]
    bad = [q for q in quotes if re.sub(r"\s+", " ", q.lower().strip(" .…")) not in pool]
    return {"cited": cited_ids, "quotes": len(quotes), "unverified": bad,
            "unknown_refs": [f"E{c}" for c in cited if int(c) > len(ev)]}
