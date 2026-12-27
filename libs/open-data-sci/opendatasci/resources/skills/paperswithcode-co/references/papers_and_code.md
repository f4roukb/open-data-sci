# paperswithcode.co — Papers and Their Code

- `GET https://paperswithcode.co/api/v1/papers/search?q={terms}&page_size=10` searches titles and abstracts, tolerating typos; `source=arxiv` leaves out blog posts and model cards, and results show `citation_count`, `has_official_implementation` and `code_repository_count`
- `GET /papers/{arxiv_id}?include_resources=true` adds the paper's repositories and project pages; `GET /research/papers/{arxiv_id}/read` returns its text as Markdown
- `GET /papers/trending` and `/papers/recent` show what is getting attention; attention is not evidence
- Lists allow about 60 requests a minute: search precisely, and wait when told to (HTTP 429)
- The catalog is partly filled by automated tools and is not complete: a paper without linked code may still have some, so look at the paper itself, the authors' pages and a repository search (see the `github-com` skill)

**Judging an implementation**
- Official code shows what the authors did; a community version may be better maintained, but check that it reproduces the reported numbers
- Look at the last commit, the open issues mentioning results that can't be reproduced, the licence, pinned dependencies, and whether trained weights and the evaluation script are included
- Many methods are already in a maintained library, which is usually easier to rely on than a research repository
- Run it on the authors' example first, then on a small sample of the data at hand, before adapting it; packages it needs may not be installable here, so read its requirements early
- Read code from a repository before running it, as any code from the internet
