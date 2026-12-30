---
name: github-com
description: 'Curated usage patterns for working with GitHub without a browser — `git clone` in `execute` for a repository''s code, and GitHub''s REST API (`https://api.github.com/...`, read with `fetch_url`) for everything else: a repo''s vitals, single files, releases, issues, pull requests and search. Load a reference here before scraping GitHub''s pages, which carry nothing the API doesn''t. These skills teach which endpoint or command to reach for and why; GitHub''s REST API reference is the authority on exact parameters and fields.'
metadata:
  app-modes: desktop
---
# github.com Skill

Curated usage patterns for working with GitHub without a browser — `git clone` in `execute` for a repository's code, and GitHub's REST API (`https://api.github.com/...`, read with `fetch_url`) for everything else: a repo's vitals, single files, releases, issues, pull requests and search. Load a reference here before scraping GitHub's pages, which carry nothing the API doesn't. These skills teach which endpoint or command to reach for and why; GitHub's REST API reference is the authority on exact parameters and fields.

- `fetch_url` saves each response to a file and returns its path: read JSON with `read_file`, or load it in `execute` (`json.load(open(path))`) to pick fields out of a large one.
- Without credentials the API allows about 60 requests an hour, and its search 10 a minute (code search needs credentials). If `fetch_url`'s description says it is authenticated on `api.github.com`, requests count against the user's own, much larger, quota and reach what the user can see, private repos included.
- Code run with `execute` can reach GitHub too (`git`, `curl`, `requests`), but without the user's credentials: prefer `fetch_url` for the API.

## Repository Reconnaissance

- file: references/repository_reconnaissance.md

How to pull a repo's vitals, read a single file without cloning, check a specific release's changelog, and clone a repo when its code is needed; load when checking out or evaluating a specific repository.

## Issues & PRs

- file: references/issues_and_prs.md

How to search a repo's issues and PRs for a known bug or its fix, read full comment threads, read a PR's diff and check its CI status; load when debugging a library's behavior or verifying whether an unmerged fix is safe to apply.

## Code & Repo Search

- file: references/code_and_repo_search.md

How to find reference implementations, search real-world code usage, and check whether a symptom is a widespread issue across GitHub with the search API; load when looking for usage examples or corroborating a suspected library-wide bug.
