# arxiv.org — Judging Credibility

- arXiv has no peer review — moderators only screen submissions, so a paper's presence there is not a quality signal by itself; the "Comments" or journal reference on the abstract page may name a venue, which is worth confirming at the venue, since the authors write it themselves
- Recent, fast-moving subfields often have the *only* citable writeup for a technique on arXiv well before (or instead of) a peer-reviewed venue — there, treat arXiv as the primary literature, while weighting reproducibility (released code, independent replications) over the claim alone
- Citations show influence, not correctness, and need time: a recent paper with none may be excellent, and a much-cited one may be cited as the thing to improve on
- Judge the experiments: were the baselines strong, recent and tuned as carefully as the new method? are there several seeds and a measure of spread? is the gain larger than that spread? could test data have been in the training data?
- Ablations show which part of a method does the work, often a simpler one than the title suggests
- Benchmarks chosen by the authors flatter their method; a later comparison by other people is stronger evidence
- Consider who benefits: a technical report from the maker of a product deserves reading as such
- Several versions are normal; what changed between them is more telling than how many there are
- When reporting a finding, say how well supported it is — one preprint, a reviewed paper, or several independent results — rather than presenting all of them as fact
