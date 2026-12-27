# Quantitative Analysis — Optimisation

**Formulating**
- Many quantitative problems can be cast as optimisation; recognising the structure (linear, quadratic, convex vs. non-convex, constrained vs. unconstrained, continuous vs. integer) determines what solvers are applicable and what guarantees are available
- Convex problems have the substantial advantage that local optima are global optima; non-convex problems may require heuristics, multiple starting points, or relaxations — and a relaxation's optimum bounds how much better any solution could be
- Reformulating often matters more than changing solver: absolute values, maxima and piecewise-linear costs can be written linearly, and a tighter formulation can turn an intractable integer problem into an easy one
- Distinguish requirements from preferences: hard constraints define what is allowed, and penalties in the objective express what is preferred, with weights that then need justifying
- With several objectives, showing the trade-off (a Pareto frontier) leaves the choice to the person entitled to make it, which a single weighted sum hides

**Solving**
- In the environment here, `scipy.optimize` covers linear and mixed-integer programs (`linprog`, `milp`), smooth constrained problems (`minimize`), least squares, and global search (`differential_evolution`)
- Numerical stability matters: poorly conditioned problems can produce results that look precise but are sensitive to small perturbations in inputs or solver tolerances; scaling variables to similar magnitudes helps most
- Supply exact gradients where practical, and check them against finite differences
- Read the solver's status, not only its answer: "converged", "iteration limit" and "infeasible" are different outcomes, and infeasibility usually means the constraints conflict, which is worth reporting

**Trusting the answer**
- Verify the solution independently: it satisfies every constraint, beats a simple heuristic or current practice, and reacts sensibly when an input changes
- Shadow prices (dual values) say what relaxing a constraint would be worth, often the most useful output for the decision
- Optimising over estimated inputs seeks out their errors: the result leans on whatever was most overestimated, and disappoints in reality — shrinkage, constraints, robust or stochastic formulations, and resampling the inputs all reduce it
- In practice, regularisation in optimisation and regularisation in statistics are the same idea expressed in different languages — both bias a solution toward simpler structure in exchange for reduced variance
- When many solutions are nearly as good, say so, and prefer the one that is simpler, more stable or closer to what is already done
