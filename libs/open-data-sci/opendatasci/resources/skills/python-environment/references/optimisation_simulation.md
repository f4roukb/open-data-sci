# Python Environment — Optimisation and Simulation

Choosing the best decision under constraints, and simulating processes. `scipy.optimize` handles small continuous problems with nothing installed.

### CVXPY
- When: convex problems written as maths: portfolio, regression with constraints, resource allocation; solvers included
- Package: `cvxpy` (import `cvxpy`) — needs approval
- Docs: https://www.cvxpy.org/
- Popular extras: none needed

### OR-Tools
- When: scheduling, routing, assignment and other combinatorial problems, with the CP-SAT solver
- Package: `ortools` (import `ortools`) — needs approval
- Docs: https://developers.google.com/optimization
- Popular extras: none

### PuLP
- When: simple linear and integer programs; version 4 changed how variables are created, so check its documentation
- Package: `pulp` (import `pulp`) — needs approval
- Docs: https://coin-or.github.io/pulp/
- Popular extras: `highs` (the HiGHS solver; install it, as PuLP may have none otherwise)

### Pyomo
- When: larger structured optimisation models; it needs a solver, such as HiGHS below, used as `appsi_highs`
- Package: `pyomo` (import `pyomo.environ`) — needs approval
- Docs: https://pyomo.readthedocs.io/en/stable/
- Popular extras: none in common use

### HiGHS
- When: a fast open-source solver for linear and integer programs, mostly used through PuLP, Pyomo or CVXPY
- Package: `highspy` (import `highspy`) — needs approval
- Docs: https://highs.dev/
- Popular extras: none in common use

### SimPy
- When: simulating queues and processes over time: call centres, factories, logistics
- Package: `simpy` (import `simpy`) — needs approval
- Docs: https://simpy.readthedocs.io/en/latest/
- Popular extras: none
