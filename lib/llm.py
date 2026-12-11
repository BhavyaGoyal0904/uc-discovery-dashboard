"""AI answers for the Ask page, grounded ONLY in retrieved customer evidence.

Flow:  question -> AI writes short customer-style search phrases -> engine retrieves matching customer sentences
(+ real counts computed by code) -> AI writes a short answer citing evidence as [E#] -> code renumbers the citations
[1], [2]... and checks that every quoted phrase is real.

Providers (whichever key is found first is used; set LLM_PROVIDER to force one):
  GROQ_API_KEY        free tier, no card   (console.groq.com)
  OPENROUTER_API_KEY  free ':free' models  (openrouter.ai)        model can be changed with OPENROUTER_MODEL
  MISTRAL_API_KEY     API needs pay-as-you-go enabled
  ANTHROPIC_API_KEY   Claude, paid
Keys are read from environment variables, Streamlit Secrets, or the project's .env file — never written in code.
Without a working key the Ask page shows the matching evidence only.
"""

from __future__ import annotations

import json
import os
import re

import pandas as pd
import streamlit as st

from lib import data

MAX_AI_ANSWERS_PER_SESSION = 10      # protects free-tier limits / the bill on a shared link
N_EVIDENCE = 60

# OpenAI-style chat endpoints (Groq, OpenRouter, Mistral all accept the same request shape)
CHAT_PROVIDERS = {
    "groq": {"key": "GROQ_API_KEY", "url": "https://api.groq.com/openai/v1/chat/completions",
             "model": "llama-3.3-70b-versatile", "fast": "llama-3.1-8b-instant", "name": "Groq · Llama 3.3 70B"},
    "openrouter": {"key": "OPENROUTER_API_KEY", "url": "https://openrouter.ai/api/v1/chat/completions",
                   "model": "meta-llama/llama-3.3-70b-instruct:free", "fast": None, "name": "OpenRouter free model"},
    "mistral": {"key": "MISTRAL_API_KEY", "url": "https://api.mistral.ai/v1/chat/completions",
                "model": "mistral-medium-latest", "fast": "mistral-small-latest", "name": "Mistral Medium"},
}
ANTHROPIC_MODEL = "claude-haiku-5-5"
ORDER = ["groq", "openrouter", "mistral", "anthropic"]

SYSTEM = """You are a customer-research analyst for Urban Company (India home services). Answer the question using ONLY
the numbered customer evidence and the computed counts you are given — public reviews, mostly from the Play Store.

Rules:
- Every claim must be supported by the evidence; cite it right after the claim like [E3] or [E3][E17].
  Never use outside knowledge about Urban Company.
- Use numbers ONLY from the "Computed counts" block. You may also say how many of the retrieved items say something
  (e.g. "several of the reviews").
- If you quote a customer, copy their exact words from the evidence inside double quotes.
- Reviews show what people WROTE, not what they did: never state a retention, repeat-booking or churn rate, and never
  treat a positive review as a returning customer or a negative review as churn.
- Say clearly when the evidence only partly answers the question, or not at all.

Style: plain, confident prose — 2 short paragraphs, about 90-160 words in total, no headings, no bullet points.
First sentence: the direct answer. Then the main reasons or patterns (most common first), with counts where available.
End with one short sentence on what reviews can't tell us, if relevant."""

EXPAND_SYSTEM = ("Turn the user's question about Urban Company customer reviews into 3-5 short search phrases (3-8 words "
                 "each) written the way customers write reviews, covering the different sides of the question "
                 "(e.g. both reasons to return and reasons not to). Include Hinglish phrasing if the question is Hinglish. "
                 'Reply with JSON only: {"phrases": ["...", "..."]}')


# ---------------------------------------------------------------- keys & providers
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


def _key_name(p: str) -> str:
    return "ANTHROPIC_API_KEY" if p == "anthropic" else CHAT_PROVIDERS[p]["key"]


def provider() -> str | None:
    forced = (secret("LLM_PROVIDER") or "").lower()
    if forced in ORDER and secret(_key_name(forced)):
        return forced
    return next((p for p in ORDER if secret(_key_name(p))), None)


def label() -> str:
    p = provider()
    if p == "anthropic":
        return f"Claude ({ANTHROPIC_MODEL})"
    return CHAT_PROVIDERS[p]["name"] if p else "none"


def client():
    """Truthy when an AI provider is configured."""
    return provider()


def _cfg(p):
    c = dict(CHAT_PROVIDERS[p])
    if p == "openrouter" and secret("OPENROUTER_MODEL"):
        c["model"] = secret("OPENROUTER_MODEL")
    return c


def _chat(p: str, messages: list, model: str, max_tokens: int, stream: bool = False, json_mode: bool = False):
    import requests
    c = _cfg(p)
    body = {"model": model, "messages": messages, "temperature": 0.2, "max_tokens": max_tokens, "stream": stream}
    if json_mode and p != "openrouter":
        body["response_format"] = {"type": "json_object"}
    r = requests.post(c["url"], json=body, stream=stream, timeout=120,
                      headers={"Authorization": f"Bearer {secret(c['key'])}", "Content-Type": "application/json"})
    r.raise_for_status()
    return r


@st.cache_resource
def _anthropic():
    import anthropic
    return anthropic.Anthropic(api_key=secret("ANTHROPIC_API_KEY"))


# ---------------------------------------------------------------- step 1: search phrases
def expand(question: str) -> list[str]:
    p = provider()
    try:
        if p == "anthropic":
            r = _anthropic().messages.create(
                model=ANTHROPIC_MODEL, max_tokens=1024, system=EXPAND_SYSTEM,
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": {
                    "type": "object", "properties": {"phrases": {"type": "array", "items": {"type": "string"}}},
                    "required": ["phrases"], "additionalProperties": False}}},
                messages=[{"role": "user", "content": question}])
            text = next((b.text for b in r.content if b.type == "text"), "{}")
        else:
            c = _cfg(p)
            r = _chat(p, [{"role": "system", "content": EXPAND_SYSTEM}, {"role": "user", "content": question}],
                      c["fast"] or c["model"], 300, json_mode=True)
            text = r.json()["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", text, re.S)
        phrases = [x for x in json.loads(m.group(0) if m else text).get("phrases", []) if isinstance(x, str) and x.strip()]
        return phrases[:5] or [question]
    except Exception:
        return [question]


# ---------------------------------------------------------------- step 2: evidence + real counts
def gather(question: str, phrases: list[str], cl: pd.DataFrame, m: pd.DataFrame, rt: pd.DataFrame, ids: set):
    parts = []
    for i, ph in enumerate([question] + phrases):
        res, method = data.search(ph, cl, ids, k=40)
        if method == "meaning":
            res = res[res.score >= 0.40]
        parts.append(res.assign(phrase_rank=i))
    ev = pd.concat(parts) if parts else cl.head(0)
    if ev.empty:
        return ev, {}
    ev = (ev.sort_values("score", ascending=False).drop_duplicates(["record_id", "sentence"])
          .groupby("record_id").head(2))
    ev = ev.assign(r=ev.groupby("phrase_rank").cumcount()).sort_values(["r", "phrase_rank"]).head(N_EVIDENCE)
    ev = ev.merge(m[["record_id", "rating", "source", "source_name", "date", "full_text", "original_file",
                     "original_row", "url"]], on="record_id", how="left").reset_index(drop=True)
    ev["eid"] = [f"E{i + 1}" for i in range(len(ev))]
    themes = [t for t in ev.theme.value_counts().index if t != "Unassigned"][:8]
    sub = rt[rt.record_id.isin(ids) & rt.theme.isin(themes)]
    counts = {t: {"reviews": int(g.record_id.nunique()),
                  "negative": int(g.review_polarity_for_theme.isin(["negative", "both"]).sum()),
                  "positive": int(g.review_polarity_for_theme.isin(["positive", "both"]).sum())}
              for t, g in sub.groupby("theme")}
    mm = m[m.record_id.isin(ids)]
    stats = {"reviews_in_scope": len(ids), "themes": counts,
             "explicit_wont_return_reviews": int((mm.return_intent == "wont_return_explicit").sum()),
             "explicit_will_return_reviews_4_5_star": int(((mm.return_intent == "will_return_explicit") & (mm.rating >= 4)).sum())}
    return ev, stats


def prompt(question: str, ev: pd.DataFrame, stats: dict) -> str:
    lines = []
    for r in ev.itertuples():
        star = f"{int(r.rating)}★" if pd.notna(r.rating) else "no rating"
        ctx = str(r.full_text)[:260].replace("\n", " ")
        lines.append(f"[{r.eid}] ({star}, {r.source_name}, theme: {r.theme}) \"{r.sentence}\"  | review context: {ctx}")
    c = ["Computed counts (whole dataset in the current filter; reviews can belong to several themes):",
         f"- Reviews in scope: {stats['reviews_in_scope']:,}",
         f"- Reviews explicitly saying they won't use UC again: {stats['explicit_wont_return_reviews']:,}",
         f"- 4-5★ reviews explicitly saying they will use UC again / recommend: {stats['explicit_will_return_reviews_4_5_star']:,}"]
    c += [f"- Theme '{t}': {v['reviews']:,} reviews ({v['negative']:,} negative, {v['positive']:,} positive mentions)"
          for t, v in stats["themes"].items()]
    return f"Question: {question}\n\n" + "\n".join(c) + "\n\nCustomer evidence:\n" + "\n".join(lines)


# ---------------------------------------------------------------- step 3: the answer
def answer_text(question: str, ev: pd.DataFrame, stats: dict) -> str:
    """Returns the full answer text (with [E#] citations)."""
    user = prompt(question, ev, stats)
    p = provider()
    if p == "anthropic":
        with _anthropic().messages.stream(model=ANTHROPIC_MODEL, max_tokens=4000, output_config={"effort": "low"},
                                          system=SYSTEM, messages=[{"role": "user", "content": user}]) as s:
            final = s.get_final_message()
        if final.stop_reason == "refusal":
            return "The model declined to answer this question."
        return "".join(b.text for b in final.content if b.type == "text")
    r = _chat(p, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], _cfg(p)["model"], 900)
    return r.json()["choices"][0]["message"]["content"]


def renumber(text: str, ev: pd.DataFrame):
    """[E12] -> [1] in order of first citation. Returns (new_text, cited evidence rows in order)."""
    order = []
    for e in re.findall(r"E(\d+)", " ".join(re.findall(r"\[[^\]]*E\d+[^\]]*\]", text))):
        if e not in order and 1 <= int(e) <= len(ev):
            order.append(e)
    num = {e: i + 1 for i, e in enumerate(order)}

    def fix(mt):
        nums = [str(num[e]) for e in re.findall(r"E(\d+)", mt.group(0)) if e in num]
        return "[" + "][".join(nums) + "]" if nums else ""
    new = re.sub(r"\[[^\]]*E\d+[^\]]*\]", fix, text)
    cited = ev.iloc[[int(e) - 1 for e in order]].copy() if order else ev.head(0)
    return re.sub(r"\s+([.,;])", r"\1", new).strip(), cited


def check(text: str, ev: pd.DataFrame) -> dict:
    pool = re.sub(r"\s+", " ", " ".join(ev.sentence.astype(str).str.lower()) + " "
                  + " ".join(ev.full_text.astype(str).str.lower()))
    quotes = re.findall(r"[\"“]([^\"”]{12,})[\"”]", text)
    bad = [q for q in quotes if re.sub(r"\s+", " ", q.lower().strip(" .…")) not in pool]
    return {"quotes": len(quotes), "unverified": bad}
