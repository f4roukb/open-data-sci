# paperswithcode.co — SOTA Leaderboards

**From a task to its results**
- Start from the task and dataset that resemble the actual problem, rather than searching for a specific paper first: `GET https://paperswithcode.co/api/v1/tasks/?q={task}`, then `GET /datasets/?q={dataset}`
- `GET /datasets/{dataset_id}/tasks/` lists the tasks a benchmark is used for, and `GET /datasets/{dataset_id}/tasks/{task_id}/metrics` their metrics
- `GET /evaluations/?dataset_id={dataset_id}&task_id={task_id}&ordering=best_rank` returns the ranked results, each with its model, scores as reported, paper and `code_url`

**Before relying on them**
- The same task often has several benchmarks — results only compare validly within the same dataset, split and metric, and with the same rules on extra training data (`uses_additional_data`)
- Scores are collected from papers, partly automatically: open the source of any number you intend to quote, and confirm the metric's direction
- A result with no linked code is a weaker basis for reuse than one with an official release
- The gap at the top is often smaller than the variation between training runs; a method slightly lower that is simpler, cheaper or better supported may be the better choice
- Benchmarks reward what they measure: check that their data, size and constraints look like the problem at hand, since rankings change between large and small data
- A method that does well on several datasets is more likely to transfer than one that leads a single one
- Rankings miss what nobody submitted, recent work and strong older baselines included; treat the top entries as candidates to test on the user's data, not as the answer
