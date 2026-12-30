# Data Science — Framing the Problem

- Vague requests benefit from being grounded in a concrete hypothesis or target metric before touching any data — the question shapes every downstream choice
- Understanding what a "good" answer looks like up front (decision to be made, threshold for action, audience) prevents wasted analysis; a useful test is to ask what the user would do differently if the answer came out one way or the other
- Naming the kind of question narrows the methods that can answer it: *descriptive* (what happened), *diagnostic* (what is associated with it), *predictive* (what will happen), *causal* (what would happen if we acted) — a frequent failure is answering a causal question with a descriptive or predictive analysis
- A metric is only defined once its unit, population, time window, numerator and denominator are — "churn rate" or "active user" can differ several-fold between reasonable definitions, so state the one used and look for the definition the organisation already uses
- Distinguishing exploratory work (generating hypotheses) from confirmatory work (testing them) matters — mixing the two silently inflates false discovery rates; when both are needed, writing down the hypothesis and test first, or keeping part of the data aside, preserves the distinction
- Checking early whether the available data can answer the question at all (right population, right period, enough events, the variable actually recorded) is cheap, and saying that it can't is a legitimate result
- When a request can be read in several ways, ask if the readings lead to materially different work and the user is there to answer; otherwise pick the most plausible one, state it with the result, and keep it easy to change
