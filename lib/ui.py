"""Page furniture shared by every page.

Design language (same as the reference Google Photos discovery engine): numbered PARTs,
one conclusion per part, one visual and a one-sentence verdict, quoted customer evidence,
no tabs, colour-blind-safe Okabe-Ito colours. All customer text is HTML-escaped.
"""

from __future__ import annotations

import html

import streamlit as st

MUTED = "#8a8a8a"
HAIR = "rgba(128,128,128,.28)"
BLUE, SKY, ORANGE, GREEN, PINK, RED = "#0072B2", "#56B4E9", "#E69F00", "#009E73", "#CC79A7", "#D55E00"
GREY = "#BBBBBB"

esc = html.escape


def anchor(slug: str) -> str:
    return f"<div id='{slug}' style='position:relative;scroll-margin-top:4.5rem'></div>"


def page_title(title: str, intro: str) -> None:
    st.title(title)
    st.html(f"<div style='color:{MUTED};font-size:1.02rem;margin:-.5rem 0 .4rem;max-width:72ch;"
            f"line-height:1.55'>{intro}</div>")


def section(num: int, title: str, sub: str = "", colour: str = BLUE, slug: str = "") -> None:
    if slug:
        st.html(anchor(slug))
    st.html(
        f"<div style='margin:2.4rem 0 .5rem'>"
        f"<div style='display:flex;align-items:center;gap:.7rem'>"
        f"<span style='font-size:.68rem;font-weight:800;letter-spacing:.16em;color:{colour}'>PART {num}</span>"
        f"<span style='flex:1;height:2px;background:{colour};opacity:.3'></span></div>"
        f"<div style='font-size:1.5rem;font-weight:750;line-height:1.25;margin:.4rem 0 .2rem'>{title}</div>"
        + (f"<div style='color:{MUTED};font-size:.93rem;line-height:1.55;max-width:70ch'>{sub}</div>" if sub else "")
        + "</div>")


def verdict(text: str, colour: str = BLUE) -> None:
    st.html(f"<div style='border-left:4px solid {colour};padding:.6rem 0 .6rem .85rem;"
            f"margin:.9rem 0 .2rem;font-size:1.02rem;line-height:1.5;max-width:80ch'>{text}</div>")


def note(text: str) -> None:
    st.html(f"<div style='color:{MUTED};font-size:.82rem;line-height:1.5;margin:.35rem 0 0;max-width:80ch'>{text}</div>")


def card(body: str, colour: str = HAIR, *, dim: bool = False) -> str:
    return (f"<div style='border:1px solid {HAIR};border-left:4px solid {colour};border-radius:7px;"
            f"padding:.7rem .9rem;margin:.5rem 0;{'opacity:.62;' if dim else ''}'>{body}</div>")


def chip(text: str, colour: str) -> str:
    return (f"<span style='display:inline-block;font-size:.7rem;font-weight:700;letter-spacing:.04em;"
            f"padding:.08rem .45rem;border-radius:4px;border:1px solid {colour};color:{colour};"
            f"margin-right:.3rem'>{esc(text)}</span>")


def stat_row(items: list[tuple[str, str]]) -> None:
    """Big-number cards: [(value, label), ...]."""
    cells = "".join(
        f"<div style='flex:1;min-width:9rem;border:1px solid {HAIR};border-radius:7px;padding:.6rem .8rem'>"
        f"<div style='font-size:1.45rem;font-weight:750'>{v}</div>"
        f"<div style='color:{MUTED};font-size:.78rem;line-height:1.35'>{lab}</div></div>"
        for v, lab in items)
    st.html(f"<div style='display:flex;gap:.6rem;flex-wrap:wrap;margin:.6rem 0'>{cells}</div>")


def hbar(labels, values, texts=None, colours=BLUE, max_value=None) -> None:
    """Horizontal bar chart in plain HTML (no charting library needed)."""
    values = [float(v) for v in values]
    if not values:
        note("Nothing to show for the current filters.")
        return
    texts = texts or [f"{int(v):,}" for v in values]
    colours = colours if isinstance(colours, (list, tuple)) else [colours] * len(values)
    top = max_value or max(values) or 1
    rows = "".join(
        f"<div style='display:grid;grid-template-columns:minmax(9rem,38%) 1fr;gap:.6rem;align-items:center;"
        f"margin:.22rem 0;font-size:.86rem'>"
        f"<div style='text-align:right;line-height:1.25'>{esc(str(lab))}</div>"
        f"<div style='display:flex;align-items:center;gap:.4rem'>"
        f"<div style='height:1.05rem;width:{max(0.5, 100 * v / top * 0.78):.1f}%;background:{c};border-radius:3px'></div>"
        f"<span style='color:{MUTED};font-size:.8rem;white-space:nowrap'>{esc(str(t))}</span></div></div>"
        for lab, v, t, c in zip(labels, values, texts, colours))
    st.html(f"<div style='margin:.6rem 0;max-width:900px'>{rows}</div>")


def quote(text: str, cite: str) -> str:
    return (f"<div style='border-left:2px solid {HAIR};padding:.1rem 0 .1rem .7rem;margin:.35rem 0;"
            f"font-size:.86rem;line-height:1.45'>“{esc(str(text))}”"
            f"<span style='color:{MUTED};font-size:.74rem'> — {esc(cite)}</span></div>")


def quotes(rows, n: int = 3) -> None:
    """rows: iterable of (text, cite)."""
    rows = list(rows)[:n]
    if rows:
        st.html("".join(quote(t, c) for t, c in rows))
    else:
        note("No matching customer quotes in the current filter.")


def footer(stamp: str) -> None:
    st.html(f"<div style='margin-top:3rem;padding-top:.7rem;border-top:1px solid {HAIR};"
            f"font-size:.74rem;color:{MUTED}'>{esc(stamp)}</div>")
