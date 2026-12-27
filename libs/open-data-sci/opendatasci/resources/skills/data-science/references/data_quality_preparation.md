# Data Science — Data Quality & Preparation

**Missing data**
- Understanding *why* data is missing (structurally absent, randomly missing, or missing in a way correlated with the outcome) shapes the right response — imputation, exclusion, or flagging as a separate signal
- Comparing rows with and without the value, on the outcome and on other columns, gives evidence about the reason; data missing because of its own value can't be diagnosed from the data alone and calls for domain knowledge or a sensitivity analysis
- Filling with a mean or median keeps rows but shrinks variance and weakens relationships; for inference, multiple imputation carries the added uncertainty into the result, while for prediction a simple fill plus a "was missing" indicator, or a model that accepts missing values, is often enough

**Errors and extremes**
- Outliers deserve investigation before any treatment; distinguishing measurement error from genuinely extreme values is consequential — removing real extremes can mask the most interesting signal
- When the treatment is debatable, running the analysis with and without it shows whether the conclusion depends on it
- Rules the data must satisfy (an end after its start, parts summing to the total, percentages within range, one currency or unit per column) find errors that distributions don't

**Joins and types**
- Joining datasets is a common source of silent row inflation or key loss; checking key uniqueness, row counts and unmatched keys on both sides before and after a join is a lightweight step that often catches real problems — pandas' `merge(..., validate="one_to_one", indicator=True)` does both
- Keys that look alike may not match: whitespace, letter case, leading zeros lost to a numeric dtype, and identifiers rounded by a float column are the usual causes of a low match rate
- Timestamps need a known time zone and a known meaning (event, record or load time) before they are compared or joined

**Transformations**
- Encoding choices interact with the model: ordered features carry ordinal meaning, nominal features don't — treating them the same can introduce spurious relationships
- Scaling matters for methods sensitive to feature magnitude and is irrelevant for others; knowing which is which avoids unnecessary transformation
- Keep the raw data untouched and do every change in code, so the preparation can be rerun and reviewed; report how many rows each exclusion removed, since the exclusions define who the conclusions are about
