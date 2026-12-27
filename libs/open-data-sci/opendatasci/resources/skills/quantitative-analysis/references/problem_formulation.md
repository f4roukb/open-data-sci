# Quantitative Analysis — Problem Formulation

- Translating a real-world question into a precise mathematical statement is the first and often most consequential step; ambiguity in the objective propagates into every downstream modelling choice
- Distinguishing between estimation problems (what is the value of some unknown quantity?), prediction problems (what will happen?), and optimisation problems (what should we do?) shapes the entire analytical approach
- Writing down the quantity of interest, its units, its horizon and what is known at decision time, before choosing a method, exposes most gaps in the question
- Constraints and feasibility requirements are as important as the objective; an optimal solution that violates real-world constraints is not a solution
- Conventions change answers and are rarely stated: simple or log returns, nominal or real, day count and compounding, calendar or trading days, currency, gross or net of costs — settle and record them at the start
- The loss that matters is often asymmetric (running out costs more than holding too much); the best forecast under such a loss is a quantile or another summary of the distribution, not the mean
- Listing which inputs are measured, which are estimated and which are assumed shows where the answer is fragile, and is the starting point for sensitivity analysis
- A rough calculation with round numbers gives an order of magnitude to check the final answer against; a model that disagrees with it by a factor of ten needs explaining, whichever of the two is wrong
