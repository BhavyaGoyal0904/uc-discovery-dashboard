# Urban Company: Customer Discovery Report
### What prevents or encourages a first-time customer from booking again? Evidence from 38,172 public reviews

**Labels used:** 🟢 **direct evidence** (the customer's own explicit words or star rating) · 🟡 **indirect evidence** (AI-inferred, or an association between things reviewers wrote) · 🔵 **hypothesis** (an untested cause-and-effect idea).

> **What this report can and cannot say.** It is built from public reviews, not booking data. It cannot tell who booked again, and it claims **no retention or 90-day repeat rate**. Positive reviews are not treated as returning customers, and negative reviews are not treated as churn. Every insight below is traceable to original reviews in `11_AI_Evidence_Log.xlsx`.

---

## 1. Data and method (short)

| Step | What was done | Output |
|---|---|---|
| Inventory | 14 CSV files inspected. 7 raw feedback sources, 2 company documents, and 5 earlier derived copies (not used, to avoid double counting) | `01_dataset_inventory.csv` |
| Cleaning | Exact duplicates removed (9), dates and text standardised, original text, IDs and URLs kept | `02_cleaned_feedback.csv` (103,243 rows) |
| Scope | Kept UC-relevant India feedback. Removed 64,865 YouTube comments not about UC, 187 non-India reviews and 19 without text | 38,172 reviews (97.8% Play Store) |
| Classification | Free, offline AI on the laptop. A zero-shot model (mDeBERTa) reads each clause; multilingual embeddings (MiniLM) group meaning; word lists find names (services, cities, apps) | `03_ai_classified_reviews.csv` |
| Themes | 23 specific themes plus 3 general groups, each matched by meaning and named from real customer phrases | `04_theme_analysis.csv` |
| Patterns | Positive vs negative; explicit repeat users; switching/alternatives; unmet needs | `05`–`09` |
| Validation | 140 original reviews read by hand, both supporting and contradicting each insight | `11_AI_Evidence_Log.xlsx` |

**Accuracy:** spot-checks found most themes 7–8/8 correct. Unmet-need detection is about 50% accurate. One finding was rejected after validation (see §6).

---

## 2. The headline

🟡 **Reviewers mostly praise the professional and the job, and the reasons they give for leaving are mostly about the system around the job:** scheduling, money, support, and what happens after the service.

- 🟢🟡 Positive reviews centre on work quality (1,958 reviews), professional skill (1,106) and politeness (695). (Evidence Log I10, 7/8 validated.)
- 🟢🟡 Negative reviews centre on reliability (1,902), unreachable support (1,691), money and refunds, and fraud perception. (I1, I2, I5, all 8/8 validated.)

This is a pattern in what people write. 🔵 Whether it is *why* customers do or do not rebook is a hypothesis to test with booking data.

---

## 3. Most important findings

### Finding 1: Money surprises and refund problems come with the strongest "won't return" language
- 🟢 **2,329 reviews** describe extra or hidden charges, refund problems, cancellation fees or feeling cheated. Examples: *"They charged total ₹3868 including service charge (part cost ₹2688 and service charge ₹1180"*; *"and deducted 100rs for cancellation without any service given"*.
- 🟢 **10.9%** of these explicitly say they won't use UC again, compared with **4.2%** of all reviews (2.6×). 🟡 This is an association.
- 🟡 Cancellation-fee complaints rose from under 1% of reviews (2024) to 1.5–2.2% (from 2026 Q1).
- ⚖️ Counter-evidence: 610 reviews praise pricing as fair or affordable.
- **Confidence: High** that the problem is frequent and real; **medium** for the link to rebooking. (I1)

### Finding 2: Booking reliability is the most common complaint, and it is growing
- 🟢 **2,065 reviews** describe late arrivals, no-shows, last-minute cancellations or reschedules, and no slots. Example: *"They simply cancelled my booking by sending msg on WhatsApp"*.
- 🟡 These reviews have the highest AI-inferred "won't return" rate (**31.6%**, vs 11.2% for all reviews).
- 🟡 Share of reviews: **4.2% (2024) → 6.7% (2026)**. Validated: the theme means the same thing in both years.
- ⚖️ 523 reviews praise punctuality, so customers notice it in both directions.
- ⚠️ InstaHelp, which is **excluded from the 90-day cohort**, is the largest category here (234 reviews). But core categories (bathroom, kitchen and deep cleaning, AC, salon) show the same complaints (validated 4/4).
- **Confidence: High.** (I2, I3, I12)

### Finding 3: Problems after the service have the strongest link to switching
- 🟢 **772 reviews** describe the appliance being damaged or the problem coming back after service, or warranty trouble. 63% are about AC, and complaints peak every April–June. Example: *"My AC's PCB went faulty on the same day after the service"*.
- 🟢 **4.3%** say they prefer or switched to an alternative, compared with **1.1%** of all reviews (4×). 🟢 10.9% explicitly say they won't return.
- ⚠️ About 6% of these reviews (the 4–5★ ones) are likely false matches, and the switching figure rests on about 33 reviews.
- **Confidence: Medium.** (I4)

### Finding 4: Customers can't reach a person when things go wrong
- 🟢 **2,238 reviews** say they cannot reach human support, or that complaints go unanswered or are closed without being resolved. Example: *"There is no Customer Support Phone Number"*.
- 🟡 This often appears alongside findings 1–3, so it may turn a fixable problem into a lasting one 🔵.
- **Confidence: High** for the problem; **medium** for independent influence. (I5)

### Finding 5: Self-described repeat customers are not uniformly loyal, and some say the service got worse
- 🟢 Of **363** reviewers who say they are repeat or long-time users, **60% gave 1–2★**. 37 explicitly say the service got worse (*"Used to be a great platform, but simply isn't reliable"*).
- ⚖️ Counter-evidence: genuinely happy long-time users exist (about 34% gave 4–5★).
- This also shows directly that **a negative review does not mean churn**: these unhappy reviewers had kept booking.
- **Confidence: Medium** (small group). (I6)

### Finding 6: When reviewers name an alternative, it is mostly local providers or other apps
- 🟢 **410 reviewers** say they prefer or switched to an alternative, mostly **local providers** (*"Better to go with local service providers, they are available for half amount"*) and **other apps**: Snabbit (93 mentions), NoBroker (80), YesMadam (41), Pronto (36). Only 11 say UC is better than the alternative.
- **Confidence: Medium-High.** The direction rule is wrong about 1 time in 8. (I8)

### Finding 7: Unmet needs: requests for more services, places and human help
- 🟡 About 700 reviews were flagged as requests, but only about half are real requests. Real examples: new services (*"add laundry service"*, cook, bike service), more cities (*"increase your reach to MIHAN Nagpur"*), human support, booking flexibility (book by room, no minimum order), and choosing a preferred professional.
- ⚖️ Many requests come from **satisfied** reviewers (4/4 validated).
- **Confidence: Low-Medium.** Treat as indicative. (I9)

---

## 4. Opportunity areas (prioritised)

All are customer-side information, trust, convenience or control ideas within the constraints (no discounts, memberships, price changes, changes to professional earnings, or changes to professional operations). Full detail: `phase5_opportunity_report.md` and `10_opportunity_prioritisation.csv`.

| # | Opportunity | Reviews | Score /18 | Example direction (to validate, not proven) |
|---|---|---|---|---|
| 1 | Money clarity & trust | 2,329 | 18 | Show all possible charges before booking; the customer approves on-site extras in the app; live refund status |
| 2 | Booking reliability | 2,065 | 15 | Early, honest risk alerts; the customer chooses when UC needs to reschedule; realistic availability at slot choice |
| 2 | Problems after the service | 772 | 15 | Check in a few days after service; the warranty is visible and claimable in one step, with status |
| 4 | Getting help | 2,238 | 14 | A clear in-app path from problem to resolution, with status; a route to a person when automation fails |
| 5 | App & booking-flow friction | 926 | 13 | Remove blockers when rebooking (location, payment choice, minimum-order surprises) |
| 6 | Work quality | 1,260 | 10 | Mostly operations (outside constraints); only expectation-setting is in scope |

🔵 **None of these is shown to increase 90-day repeat bookings.** That needs booking data and an experiment (§7).

---

## 5. What the data does NOT answer

1. 🔵 **How customers recognise the next need and whether they remember UC** (research question B). Only about 11 reviews contain any need-recognition wording (I11). Reviews cannot answer this.
2. **The actual 90-day decision.** There are no booking or customer IDs.
3. **Silent customers**, whether happy or lost, who never write reviews.
4. **Representativeness.** 46% of reviews are 1★, 98% come from the Play Store, and a service is named in only 28% and a city in 1.6%. City comparisons are not reliable.

---

## 6. Corrections made during validation

- **Rejected:** "58 negative reviews explicitly say they will book again". All 8 checked were rule errors (negations, re-booking a slot, Hindi "dobara"). (I7)
- **Lowered:** unmet-need accuracy, from about 70% to about 50%.
- **Noted:** at least one non-India review (*"$40 cancellation fee"*) slipped through the country filter.

---

## 7. What is needed to validate (booking-level data)

| Data | Validates |
|---|---|
| Bookings: customer, category, city, dates, status, shown vs charged price | The real 90-day cohort repeat rate (excluding InstaHelp, redos, warranty and refunded bookings) |
| Reschedule and cancel events: who initiated, lead time, arrival vs slot | Finding 2 |
| Charges, add-ons, cancellation fees, refunds and their timing | Finding 1 |
| Warranty claims, revisits and outcomes | Finding 3 |
| Support tickets: channel, reached a human, resolution time | Finding 4 |
| In-app ratings for *every* booking | Removes public-review bias; tests whether ratings predict rebooking |
| App events: failed checkouts, "no slots", location errors | Friction, and unmet needs |

**Sequence:** measure the baseline repeat rate → compare first-time customers who did and did not experience each problem (controlling for category, city, price and month) → interview customers who did not return → **experiment** on the most supported opportunity. Only an experiment can show that a change increases repeat bookings.
