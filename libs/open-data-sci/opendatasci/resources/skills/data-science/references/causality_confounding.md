# Data Science — Causality & Confounding

**Reasoning about cause**
- Correlation between two variables rarely tells you which causes which, or whether a third variable drives both — most real-world datasets are observational and can't establish causation without additional assumptions or experimental design
- Drawing the assumed causes as a graph, even informally, makes those assumptions discussable and shows what to adjust for; the data alone can't choose the graph
- Confounders — variables that influence both the feature and the outcome — can make a spurious relationship look real or mask a genuine one; identifying and controlling for them is central to any analysis aimed at understanding what to do, not just what happened
- Controlling for more is not always better: adjusting for a *mediator* (on the path from cause to effect) removes part of the effect being measured, and adjusting for a *collider* (caused by both) creates an association that isn't there; variables measured before the cause are the safer candidates
- Selection bias and survivorship bias are pervasive: the data available is often not a random sample of the population of interest (e.g., only active customers, only completed transactions, only surviving products); the conclusions drawn are only as valid as that sample
- Simpson's paradox is surprisingly common: a trend visible in aggregate can reverse when broken down by a subgroup — which of the two answers the question depends on the causal structure, not on which looks cleaner

**Designs, and what each one asks you to believe**
- A randomised experiment balances known and unknown confounders on average; where it is feasible, proposing one may serve the user better than a complicated observational analysis
- Regression adjustment, matching and propensity weighting assume every important confounder was measured, and need treated and untreated units that resemble each other
- Difference-in-differences assumes both groups would have moved in parallel without the change; earlier periods can make that more or less plausible, not prove it
- Regression discontinuity uses a cutoff that units can't precisely manipulate, and speaks only for those near it; instrumental variables need something that affects the outcome only through the cause, which can be argued but not fully tested
- A before-and-after comparison with no control group attributes to the change everything else that happened at the time

**Checks**
- Placebo tests (an outcome, period or group that should show no effect) and estimates of how strong an unmeasured confounder would have to be to explain the result say more than a small p-value
- Feature importance and coefficients from a predictive model describe what helps prediction, not what would happen if a feature were changed
- Match the wording to the evidence: "is associated with" when only that is supported, and the assumptions beside any causal claim
