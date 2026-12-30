# arxiv.org — Searching Effectively

- The API is the most reliable way to search from here: `GET https://export.arxiv.org/api/query?search_query=cat:stat.ML+AND+abs:%22conformal+prediction%22&sortBy=submittedDate&sortOrder=descending&max_results=20` returns titles, abstracts, dates, categories and comments as Atom XML
- Fields narrow a query: `ti:` (title), `abs:` (abstract), `au:` (author), `cat:` (category, e.g. `cs.LG`, `stat.ML`, `cs.CL`), `all:`; combine them with `AND`, `OR`, `ANDNOT`, quote phrases with `%22`, and limit dates with `submittedDate:[202601010000+TO+202612312359]`
- arXiv asks for no more than one request every three seconds, one at a time; ask for more results per request rather than more requests, and wait before retrying when refused
- Search matches words, not meaning: the same idea often goes by several names, so try the synonyms, then reuse the vocabulary of the first good paper found
- Searching by relevance finds what is established and by date what is new; one of the two alone gives a skewed picture
- A paper's primary and cross-listed categories point to neighbouring fields worth searching
- From one good paper, its references lead backwards and the papers citing it lead forwards (Semantic Scholar and Google Scholar list them); a survey or a benchmark paper maps a field faster than many searches. The `paperswithcode-co` skill searches by meaning and links papers to code
- The category listing pages (`https://arxiv.org/list/<category>/recent`) show the latest submissions — worth checking when the goal is "what's new" rather than "what exists"
- Finding nothing after several wordings is a result worth reporting, along with the queries tried, but not proof that nothing exists
