# kaggle.com — Navigating a Competition

**Getting at the content**
- Kaggle's pages are built in the browser, so `fetch_url` returns almost nothing readable from them; a web search limited to the site (`site:kaggle.com <competition> writeup`) finds pages and often their substance, and the user can paste or save what matters
- The competition's data, submissions and leaderboard need an account that has accepted the rules: ask the user to download the files into the workspace, and to submit the files you prepare

**Where the information is**
- The **Overview** gives the task, timeline, evaluation metric and submission format (column order, required precision, header expectations, prediction range); the format is part of the contract, and mismatches cost submissions
- The **Rules** decide what is allowed: external data and pre-trained models, their licences, sharing code between teams, team size, daily submissions, and how many final submissions count — read them before planning, since a winning solution that breaks one is disqualified
- Some are *code competitions*: a notebook is submitted and rerun on hidden data, with limits on time and hardware and usually no internet, so the whole inference pipeline must fit them
- The **Data** tab is the source of truth for file schemas, column descriptions, and how the test set was made
- The **Discussion** tab concentrates the highest-density information — data problems, label errors, evaluation edge cases, host clarifications; pinned and host posts come first
- The **Code** tab shows what others do: "Most Votes" surfaces popular starting points and EDA, "Best Score" and "Most Recent" what is ahead of them; popular is not the same as correct, so check a notebook's validation before building on it
- The **Leaderboard** shows the public score, computed on part of the test set stated on the page; a high public rank is not a reliable predictor of the final one, which uses the rest

**Using it well**
- Public notebooks blended into one another raise the public score and overfit it; treat them as sources of ideas to test in your own validation
- If a leak is found, check what the rules and host say about it, and tell the user rather than quietly relying on it
- Credit the notebooks and posts an approach came from
