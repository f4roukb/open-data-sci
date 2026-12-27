# Data Science Competitions — Phase 6: Hyperparameter Tuning

**Planning**
- A tuning budget — number of trials, wall-clock cap — set before search starts prevents the common failure mode of tuning expanding to fill all available time with diminishing returns; plot the best score against the number of trials to see when they set in
- The search strategy matches the budget: Bayesian optimisation for large continuous spaces, random search for moderate spaces, grid search for small or discrete spaces where exact coverage and reproducibility of the search matter more than efficiency
- Running the search on a representative subsample and validating the best few on the full dataset is a common speed-cost tradeoff; subsampling favours simpler models, so recheck the regularisation at full size

**Knowledge & Information**
- The same CV scheme used for evaluation should be used for tuning to keep estimates consistent and comparable
- Reporting the distribution of CV scores across configurations (not only the best) characterises sensitivity and reveals whether the winner is a stable optimum or a lucky tail draw
- For boosted trees, the high-leverage hyperparameters are typically learning rate, number of leaves / max depth, min child weight / min data in leaf, L1/L2 regularisation, feature/row subsampling fractions, and early-stopping rounds
- For neural networks, learning rate and learning-rate schedule, batch size, optimiser choice, weight decay, dropout, and augmentation strength dominate; architecture changes often matter less than these
- Successive halving and Hyperband prune unpromising configurations early and cut search cost considerably while typically preserving good configurations; the pruning can occasionally drop late-bloomers whose early loss is high but whose converged optimum is strong, so a full evaluation budget on a small confirmation slate is a reasonable hedge when search outcomes are surprising
- Winning hyperparameters from past competitions on the same data modality are useful starting points and suggest ranges, though the best values depend on data size and noise

**Tricks**
- Persisting the full search history (every trial's parameters, score, and intermediate state) enables resuming after interruptions, inspecting parameter importance, and warm-starting future searches in the same competition
- A coarse-to-fine schedule — a wide search with few trials, then a narrow search around the best region — is more efficient than a single broad search
- Comparing the tuned model with the untuned one inside the ensemble, not only alone, shows whether the tuning mattered
- Tuning multiple models in parallel using independent studies, then ensembling, often yields more total signal than exhaustively tuning a single model
