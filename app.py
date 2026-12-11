"""Urban Company Customer Discovery Engine — entry point and router.

Run from the project folder:   streamlit run app.py

Pages live in views/, shared parts in lib/. Navigation is declared here with st.navigation
so the app's sections are visible in the code; the sidebar is drawn by lib/nav.py.
"""

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
VIEWS = HERE / "views"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib import data, nav, ui  # noqa: E402

st.set_page_config(page_title="UC Customer Discovery Engine", page_icon="🔎", layout="wide",
                   initial_sidebar_state="expanded")

FRONT = "data_bank"
SECTIONS = [st.Page(VIEWS / f, title=t, icon=i, url_path=u, default=(u == FRONT))
            for f, t, i, u, _ in nav.PAGES]
page = st.navigation(SECTIONS, position="hidden")

D = data.load()
nav.render(page.url_path or FRONT, VIEWS, D["m"])
_syn = int((data.filtered(D["m"]).source == "synthetic").sum())
if _syn:
    st.warning(f"⚠︎ Includes {_syn:,} SYNTHETIC reviews written for learning — not real customer evidence. "
               "Untick 'Synthetic (written for learning)' in the sidebar Source filter to see real reviews only.")
page.run()
ui.footer(data.stamp(D["m"]))
