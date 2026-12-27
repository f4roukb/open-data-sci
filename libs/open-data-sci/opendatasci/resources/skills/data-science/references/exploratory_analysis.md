# Data Science — Exploratory Analysis

- Data rarely arrives in the shape expected; profiling shape, dtypes, missing value rates, cardinality, and basic descriptive stats early tends to surface surprises before they become silent errors
- Looking at actual rows (first, last, and a random sample) catches what summaries hide: headers read as data, numbers stored as text, mixed date formats, footers and totals among the records
- Checking what was read against an outside reference — a row count, a known total, the documented date range — is the quickest way to find that a file was truncated or parsed wrongly
- Duplicate rows, near-constant columns, and unexpected nulls can distort aggregations and models in ways that are hard to trace later; missing values are often disguised as `0`, `-1`, `999`, `1970-01-01`, `"N/A"` or an empty string
- For numeric distributions, tools like histograms and box plots reveal skew, modality, and outlier structure; for categoricals, frequency distributions expose long tails and rare levels worth knowing about before modelling
- Spikes at round numbers, limits or a single value usually say something about how the data was recorded (defaults, caps, manual entry) rather than about the world
- Correlation analysis (linear and monotonic) helps map feature relationships, but a coefficient summarises only one shape: plot the relationships that matter, since very different patterns share the same correlation
- Time-indexed data rewards a chronological view before any aggregation — gaps, seasonality, trend breaks, and data collection artefacts tend to show up immediately and change how the data should be handled; the last period is often incomplete, which looks like a drop
- Counting how many comparisons were looked at keeps discoveries honest: a pattern found by scanning many plots is a hypothesis to confirm, not a finding
- Exploration has done its job when it can say what one row is, which columns can be trusted, what limits the conclusions, and which questions are worth pursuing; recording those points saves the next step, and the next session, from repeating it
