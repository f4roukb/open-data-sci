# github.com — Repository Reconnaissance

- `GET https://api.github.com/repos/{owner}/{repo}` returns a repo's vitals as JSON — stars, language, topics, `archived`, `fork` (and its `parent`), `default_branch`, `pushed_at` — so prefer it over the human-facing page, which carries nothing the API doesn't
- Checking `archived`, `fork` and `pushed_at` before trusting a repo's code avoids building on dead weight or on a stale copy of the real project
- `https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}` returns a single file (a README, a config, one module) without a clone and without spending API quota; `{ref}` is a branch, tag or commit, so pin a tag when the version matters
- `GET /repos/{owner}/{repo}/releases/latest`, or `/releases/tags/{tag}`, returns a release's notes directly — faster and more precise than cloning and grepping `CHANGELOG.md`, and the right first check before upgrading a pinned dependency; `/releases` lists them, newest first
- `git clone --depth 1 https://github.com/{owner}/{repo}` in `execute` is worth it once more than a couple of files are needed (browsing several modules, running the repo's own tests); add `--branch {tag}` for a given version. Clone into the workspace, where files persist, and leave it out of what you report
- `git log`, `git blame` and `git grep` in the clone answer "when and why did this change" without further API calls; a shallow clone has no history, so drop `--depth 1` when history matters
