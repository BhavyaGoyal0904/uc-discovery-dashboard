"""Pinned sidebar navigation ("THE ENGINE") with same-page section links, plus the filters."""

from __future__ import annotations

import streamlit as st

from lib import data

MUTED = "#8a8a8a"
HAIR = "rgba(128,128,128,.28)"

# (file in views/, title, icon, url_path, [(slug, label)])
PAGES = [
    ("data_bank.py", "Data Bank", "🗂️", "data_bank", [
        ("what-was-read", "What was read"), ("set-aside", "What was set aside"),
        ("thinnest", "Where it is thinnest"), ("how-read", "How each review was read"),
        ("browse", "Read the reviews")]),
    ("analysis.py", "Analysis", "📊", "analysis", [
        ("themes", "What customers write about"), ("biases", "Correcting for two biases"),
        ("praise-vs-complaint", "Praise vs complaints"),
        ("return", "Returning vs not returning"), ("repeat", "Repeat customers"),
        ("alternatives", "Alternatives outside UC"), ("moved-on", "Fine, but went elsewhere"),
        ("unmet", "Unmet needs"),
        ("categories", "By service category"), ("time", "Over time"), ("cannot", "What reviews can't tell us")]),
    ("opportunities.py", "Opportunities", "🎯", "opportunities", [
        ("first", "What to look at first"), ("all", "Every opportunity"),
        ("scoring", "How they were scored"), ("validate", "What to validate next")]),
    ("evidence.py", "Evidence Log", "🧾", "evidence", [
        ("insights", "Every insight, checked"), ("samples", "Reviews read by hand")]),
    ("ask.py", "Ask", "💬", "ask", []),
    ("how_it_works.py", "How it works", "⚙️", "how_it_works", [
        ("accuracy", "How accurate each AI step was"),
        ("models", "The AI inside the engine"),
        ("limits", "What it cannot tell you")]),
]


def _css() -> str:
    return ("<style>"
            "@media (min-width: 900px){"
            "[data-testid='stSidebarCollapseButton'],[data-testid='stSidebarCollapsedControl']{display:none !important}"
            "[data-testid='stSidebar']{min-width:17rem !important;max-width:17rem !important;"
            "transform:none !important;visibility:visible !important}}"
            ".navsub a{display:block;padding:.16rem 0 .16rem .2rem;font-size:.82rem;line-height:1.35;"
            "color:inherit;opacity:.62;text-decoration:none}"
            ".navsub a:hover{opacity:1;text-decoration:underline}"
            "</style>")


def render(current: str, views_dir, m) -> None:
    with st.sidebar:
        st.html(_css())
        st.html(f"<div style='font-size:.66rem;font-weight:800;letter-spacing:.16em;color:{MUTED};"
                f"margin:.2rem 0 .5rem'>THE ENGINE</div>")
        for filename, title, icon, url_path, subs in PAGES:
            st.page_link(str(views_dir / filename), label=f"**{title}**", icon=icon)
            if url_path == current and subs:
                st.html("<div class='navsub' style='margin:.1rem 0 .5rem .95rem;"
                        f"border-left:1px solid {HAIR};padding-left:.6rem'>"
                        + "".join(f"<a href='#{s}'>{lab}</a>" for s, lab in subs) + "</div>")
        data.render_filters(m)
        st.html(f"<div style='margin-top:1.2rem;padding-top:.7rem;border-top:1px solid {HAIR};font-size:.72rem;"
                f"color:{MUTED};line-height:1.5'>Public reviews only · phone numbers and emails removed · "
                f"every quote traceable to its original review.</div>")
