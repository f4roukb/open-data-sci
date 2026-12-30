# Quantitative Analysis — Communicating Quantitative Results

- Lead with the answer to the question asked, with its uncertainty and what it means for the decision; the method follows for those who need it
- Numerical precision in outputs should match the precision of the inputs; reporting eight decimal places from a model estimated on noisy data implies false certainty
- Every figure needs its unit, period, currency, and basis (annualised or not, gross or net, real or nominal, percent or percentage points)
- Assumptions deserve explicit documentation: a result is only as valid as the assumptions that support it, and readers need to be able to evaluate those assumptions for themselves
- Sensitivity analysis — showing how conclusions change as key inputs or assumptions vary — is often more valuable than a single point result, particularly when inputs are uncertain or contested; stating the value at which the decision would flip is the most useful form of it
- The practical significance of a quantitative result (does the difference matter for the decision at hand?) is distinct from its statistical significance and should always be addressed
- Express probabilities in more than words, since "likely" means very different things to different readers; frequencies ("about 1 year in 20") are understood better than small percentages
- Keep historical results, model output and forecasts visibly apart, and say when performance is simulated
- State what the analysis doesn't cover, and what evidence would change the conclusion
- Make it reproducible: data source and date, code, parameters and seeds, so that the same inputs give the same figures
