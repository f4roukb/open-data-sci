# Data Science — Statistical Testing

**Before testing**
- Stating the hypothesis, the metric, the comparison and the smallest effect that would matter before looking at the outcome keeps the test honest
- Sample size and statistical power deserve attention before interpreting null results — a study that fails to detect an effect may simply be underpowered; estimate the power for the smallest effect that matters, not for the effect observed, which only restates the p-value
- The unit of analysis should be the unit that was sampled or randomised: testing page views when users were assigned treats correlated rows as independent and overstates significance; aggregate to that unit, or use cluster-robust errors or a mixed model

**Choosing a method**
- The right test depends on data structure, distribution, and the independence assumptions that can actually be defended — parametric tests have assumptions worth checking before applying; independence usually matters more than normality, which large samples forgive for means unless tails are heavy
- Paired or repeated measurements need a paired method, which is also more sensitive
- For comparing two means, Welch's version of the t-test doesn't assume equal variances and costs little when they are equal
- Non-parametric alternatives trade statistical power for fewer assumptions; they also answer a different question — Mann–Whitney compares whole distributions, not means or, in general, medians
- Permutation tests and the bootstrap apply to almost any statistic, provided the resampling respects the structure of the data (by cluster, by block of time)
- Pre-testing assumptions with another test and choosing accordingly has its own errors: with small samples those tests miss violations, with large ones they flag harmless ones; plots and knowledge of the process are better guides

**Reading the result**
- Testing many hypotheses simultaneously inflates false positives in ways that compound quickly; multiple comparison correction adjusts for this but also reduces sensitivity — the right correction depends on whether you're guarding against any false positive (Holm) or controlling the proportion of false discoveries (Benjamini–Hochberg)
- Metrics, subgroups, time windows and outlier rules tried along the way count as comparisons too, even when only one is reported
- P-values and effect sizes answer different questions: significance says how surprising the data would be if there were no effect; effect size says whether it's large enough to matter — both are needed to judge a result
- Confidence intervals communicate uncertainty more directly than p-values alone and translate more naturally into business language; an interval that includes both no effect and an important one means the data can't tell, not that there is no effect
- One significant and one non-significant result are not evidence of a difference between them; test the difference itself
- To argue that two things are practically the same, use an equivalence test against a margin fixed in advance

**Experiments**
- Checking the split first (does the ratio of units match the design?) catches broken assignment or logging, after which no test of the outcome is trustworthy
- Stopping as soon as the result turns significant inflates false positives considerably; fix the duration beforehand or use a sequential method designed for repeated looks
- Adjusting for a pre-experiment measurement of the same metric narrows intervals at no cost in bias; run whole weeks when behaviour follows a weekly cycle
