# github.com — Code & Repo Search

- GitHub's search syntax (qualifiers such as `language:`, `stars:>`, `pushed:>`, `in:readme`) is documented in its search reference — treat any specific qualifier as a starting guess to verify, not a fact to memorize
- `GET https://api.github.com/search/repositories?q={terms}+language:python&sort=stars` finds reference implementations for a paper, technique, or SOTA result — pair with the `arxiv-org`/`paperswithcode-co` skills when the paper itself links to no code, or the linked repo has gone stale
- Narrowing by language, recency (`pushed:>{date}`) or star count before reading results avoids wading through abandoned or toy repos that happen to match the query text
- `GET /search/code?q={terms}+language:python` finds real-world usage examples across public repos — the fastest way to see how a library or API is actually called in practice — but only with credentials: if `fetch_url` isn't authenticated on `api.github.com`, search repositories instead and read their code
- `GET /search/issues?q={terms}` without a `repo:` qualifier searches across all of GitHub — useful for confirming whether a symptom is a widespread dependency-compatibility issue rather than specific to the one project being debugged
- Stars measure popularity: before relying on a repository, look at its tests, recent activity, open issues and licence, and compare more than one
- Code found this way is an example, not an authority: it may be outdated, wrong for the installed version, or under a licence that restricts copying; prefer the library's own documentation and tests for how an API should be used
- Search allows few requests a minute: write one precise query rather than many broad ones
