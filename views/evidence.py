"""Evidence Log — every important insight, its traceable customer evidence, and the reviews read by hand
(supporting AND contradicting) to check it."""

import pandas as pd
import streamlit as st

from lib import data, ui

D = data.load()
log, val = D["log"], D["val"]

ui.page_title("Evidence Log", "How the engine moves from raw reviews to insights. Every quote is copied word for word "
              "from the original CSV and carries its review ID, file and row. Each insight was checked by reading "
              "original reviews — ones that support it and ones that could contradict it.")


def conf_colour(c):
    c = str(c)
    return ui.RED if c.startswith("Low (finding rejected") else ui.GREEN if c.startswith("High") else \
        ui.ORANGE if c.startswith("Medium") else ui.GREY


def score(s):
    return s.str.startswith("correct").sum() + 0.5 * s.str.startswith("partly").sum()


sup = val[val.sample_type == "supporting"].groupby("insight_id").verdict.agg(lambda s: f"{score(s):g}/{len(s)}")
con = val[val.sample_type == "contradicting"].groupby("insight_id").verdict.agg(lambda s: f"{score(s):g}/{len(s)}")
ui.stat_row([(f"{len(log)}", "insights logged"), (f"{len(val)}", "original reviews read by hand"),
             (f"{(log['Confidence'].str.startswith('High')).sum()}", "high confidence"),
             (f"{(log['Confidence'].str.contains('rejected')).sum()}", "finding rejected after checking")])

# PART 1 ----------------------------------------------------------------
ui.section(1, "Every insight, checked", "Green = high confidence · orange = medium · red = rejected.", ui.BLUE,
           slug="insights")
for r in log.itertuples(index=False):
    row = dict(zip(log.columns, r))
    iid = row["Insight ID"]
    qs = []
    for q, ref in zip(str(row["Original customer evidence"]).split("\n"), str(row["Review ID / source URL"]).split("\n")):
        qs.append(ui.quote(q.strip().strip('"').rsplit('" (', 1)[0].strip('"'), ref))
    finding = str(row["AI finding"]).split("  >>  ")[0]
    if "rejected" in str(row["Confidence"]).lower():
        finding = "❌ REJECTED after checking the original reviews — " + finding
    n_rev = int(row["Supporting review count"])
    chips = (ui.chip(str(row["Evidence type"]).split(" (")[0], ui.BLUE)
             + ui.chip(str(row["Confidence"]).split(" — ")[0], conf_colour(row["Confidence"]))
             + ui.chip(f"{n_rev:,} reviews", ui.GREY)
             + ui.chip(f"supporting checks {sup.get(iid, '–')}", ui.GREEN)
             + ui.chip(f"contradicting genuine {con.get(iid, '–')}", ui.ORANGE))
    st.html(ui.card(f"<div style='font-weight:750'>{iid} · {ui.esc(finding)}</div>"
                    f"<div style='margin:.35rem 0'>{chips}</div>" + "".join(qs), conf_colour(row["Confidence"])))
    with st.expander(f"{iid} — full log entry"):
        for k in ["Research question", "Analysis prompt", "Dataset/source", "AI finding", "Validation",
                  "Bias/limitation", "Confidence"]:
            st.markdown(f"**{k}:** {row[k]}")

# PART 2 ----------------------------------------------------------------
ui.section(2, "The reviews read by hand", "For each insight: 8 random supporting reviews (was the AI right?) and 4 "
           "that could contradict it (to avoid only seeing what we expect).", ui.ORANGE, slug="samples")
iid = st.selectbox("Insight", log["Insight ID"].tolist())
st.dataframe(val[val.insight_id == iid][["sample_type", "verdict", "contradiction_tested", "rating", "original_text",
                                         "record_id", "file", "row"]],
             width="stretch", hide_index=True,
             column_config={"original_text": st.column_config.TextColumn("Original review", width="large")})
ui.note("One finding (I7: “58 negative reviews say they will book again”) was rejected here — none of the checked "
        "reviews actually said so. The rule had misread negations and phrases like “book again” (re-booking a slot).")
