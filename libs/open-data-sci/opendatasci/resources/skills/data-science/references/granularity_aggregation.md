# Data Science — Granularity & Aggregation

- "What does one row represent?" is one of the most important questions to establish early — grain mismatches between datasets are a frequent source of silent errors when joining or comparing; verify the answer by checking that the columns believed to identify a row are actually unique
- Aggregation choices (sum vs. mean vs. median, weekly vs. monthly, per-user vs. per-event) embed analytical decisions that change what the numbers mean; making them explicit prevents misinterpretation
- Aggregating too early can destroy signal; aggregating at the wrong level can introduce it artificially — a relationship between group averages need not hold for the individuals in them
- An average of averages weights a group of ten like a group of ten thousand; computing ratios from summed numerators and denominators avoids it, unless each group is meant to count equally
- Bringing tables to the same grain *before* joining them prevents double counting: a one-to-many join repeats the "one" side's amounts, and every later sum includes the repeats
- Distinct counts, medians and percentiles can't be added up or averaged across groups; they need the finer data
- Changes in an aggregate can come from the groups changing or from their mix changing; splitting the two often explains a movement that looks mysterious
- Small groups produce the most extreme rates by chance alone, so rankings by rate are dominated by them; show the group sizes, and consider a minimum size or shrinkage towards the overall rate
- Repeated rows of the same entity are not independent observations: the sample size for inference is closer to the number of entities than the number of rows
- Groups with no rows vanish from a group-by rather than appearing as zero, which biases averages over time; reindexing to the full set of periods or categories makes the gaps visible
