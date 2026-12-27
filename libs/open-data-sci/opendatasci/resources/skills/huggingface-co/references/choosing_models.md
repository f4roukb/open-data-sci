# huggingface.co — Finding and Vetting a Model

**Finding**
- `https://huggingface.co/api/models?pipeline_tag=<task>&search=<terms>&sort=downloads&limit=20` lists candidates; `sort=trendingScore` shows what is new, `filter=<language or library>` narrows, and `filter=arxiv:<id>` finds models tied to a paper
- Downloads favour old and default models, and trending favours novelty; look at both
- Fine-tuned versions for a domain or language often beat a larger general model on it

**Reading the repository**
- `https://huggingface.co/<id>/raw/main/README.md` is the model card, `https://huggingface.co/api/models/<id>` the metadata, and `https://huggingface.co/api/models/<id>/tree/main` the files with their sizes
- Look in the card for the intended use, training data, languages, maximum input length, the expected input format (prefixes, chat template, normalisation), and limitations; a wrong input format quietly ruins results
- Check the licence, including any on the base model, against the intended use; "open" weights may forbid commercial use
- `gated` models need an account that accepted the terms, and code here has no token: ask the user to download them into the workspace, or choose another
- Prefer weights in `safetensors`: pickle-based files can run code when loaded, and `trust_remote_code=True` runs the repository's own; read it, and tell the user, before enabling it
- Pin the `revision` (a commit) for anything to be reproduced, since repositories change

**Will it fit?**
- The weight files' size is the best estimate of the memory needed for them; otherwise count about 2 bytes per parameter at 16-bit, 1 at 8-bit, and 0.5–0.6 at 4-bit
- Add room for activations and, for language models, a cache that grows with context length and number of simultaneous requests; long contexts can need as much again as the weights, and training several times more
- Quantized versions make larger models usable at some cost in quality, which varies with the task: compare on examples rather than assuming it is small. Check that the libraries available can load the format (GGUF, AWQ, GPTQ, ...)
- Measure speed on the actual machine with realistic inputs before promising it for a large batch
