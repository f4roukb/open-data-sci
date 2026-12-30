# huggingface.co — Leaderboards

**Finding the right one**
- Leaderboards appear, move and stop being updated within months, so look for the current one for the *category* needed and check its last update before trusting it: `https://huggingface.co/api/spaces?search=<topic>+leaderboard&sort=likes&limit=10&expand=lastModified&expand=likes`
- Benchmark datasets on the Hub also collect scores reported by models: `https://huggingface.co/api/datasets?filter=benchmark:official` lists them, and `https://huggingface.co/api/datasets/<id>/leaderboard` returns one's ranking as JSON; `"verified": false` marks scores that only their submitter vouches for
- Known starting points, to be checked rather than assumed current: `mteb/leaderboard` (text embeddings, with separate retrieval and reranking views), `hf-audio/open_asr_leaderboard` (speech recognition), `hf-audio/open_tts_leaderboard` and `TTS-AGI/TTS-Arena-V2` (speech synthesis), `lmarena-ai/arena-leaderboard` (language models, by human preference)
- Leaderboard Spaces are interactive apps, so `fetch_url` rarely shows their tables; look for the results file or dataset the Space loads (`https://huggingface.co/api/spaces/<id>/tree/main`), search the web, or ask the user to look
- The `paperswithcode-co` skill covers rankings by research task

**Reading it**
- Filter to the sizes, licences and languages that are usable *before* comparing scores, rather than picking the top-ranked model and discovering afterward that it doesn't fit
- Read the column that matches the use: retrieval rather than the overall average for search, the target language rather than English, and speed beside accuracy (a real-time factor for speech)
- Benchmarks and human preference rank models differently; both are signals, and neither is the user's task
- Scores can be inflated by benchmark questions in the training data; private or recent test sets are more trustworthy, and small gaps between neighbours mean little
- A leaderboard yields a shortlist: test two or three candidates on a sample of the user's own data, with the metric that matters to them, before recommending one
