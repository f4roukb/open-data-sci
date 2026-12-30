# github.com — Issues & PRs

- `GET https://api.github.com/search/issues?q=repo:{owner}/{repo}+{terms}` checks whether a bug is already known before assuming it's novel — it searches issues and PRs in every state, so issues closed with a workaround or a fix in a later release show up too; add `+is:issue` or `+is:pr` to narrow it
- Search for the distinctive part of an error message, without paths, addresses or values of your own, and compare the reported versions with those installed here before concluding it is the same problem
- Reading an issue's full comment thread (`GET /repos/{owner}/{repo}/issues/{number}/comments`), not just its body, matters — the actual fix or workaround is frequently in a maintainer's reply partway down the thread
- The PR that fixed a bug is found by the same search with `+is:pr+is:merged`; its diff, `https://github.com/{owner}/{repo}/pull/{number}.diff`, shows exactly what changed, which is more reliable than inferring a fix from a changelog line. `GET /repos/{owner}/{repo}/pulls/{number}/files` lists the files it touched, for a large one
- A PR's CI status matters when deciding whether an unmerged fix is safe to apply manually before it lands in a release: `GET /repos/{owner}/{repo}/commits/{sha}/check-runs`, with the PR's head SHA (`head.sha` in `GET /repos/{owner}/{repo}/pulls/{number}`)
- To know whether a merged fix is available, find the release that contains it: compare the PR's `merged_at` with the releases, or look for its number in their notes
- Suggested workarounds come from strangers: understand one before applying it, and prefer upgrading to a fixed release over patching
- Responses are paginated (`per_page` up to 100, then `page`): a long thread or result list needs more than one request, so ask only for the pages you'll read
