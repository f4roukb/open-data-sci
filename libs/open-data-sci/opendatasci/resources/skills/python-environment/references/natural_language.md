# Python Environment — Natural Language

Working with text. For embeddings and pretrained language models, see Deep Learning; for a first text classifier, scikit-learn's `TfidfVectorizer` with a linear model needs nothing installed.

### spaCy
- When: tokens, lemmas, parts of speech and named entities at speed
- Package: `spacy` (import `spacy`)
- Docs: https://spacy.io/usage
- Popular extras: none in common use
- Models aren't on PyPI and `spacy download` can't install into the environment: download the model's wheel from `https://github.com/explosion/spacy-models/releases` with `curl`, unzip it in the workspace, and pass `spacy.load` the folder inside it that holds `config.cfg`. `spacy.blank("en")` needs none

### NLTK
- When: classic text processing: stemming, stop words, n-grams, VADER sentiment
- Package: `nltk` (import `nltk`)
- Docs: https://www.nltk.org/
- Popular extras: none in common use
- Its corpora download from GitHub, which is reachable: append a workspace folder's full path to `nltk.data.path`, then `nltk.download(name, download_dir=...)` into it

### Gensim
- When: topic models (LDA) and word vectors (Word2Vec, FastText) trained on a large collection of texts
- Package: `gensim` (import `gensim`) — needs approval
- Docs: https://radimrehurek.com/gensim/
- Popular extras: none in common use

### wordcloud
- When: a picture of the most frequent words; a bar chart compares them better
- Package: `wordcloud` (import `wordcloud`) — needs approval
- Docs: https://amueller.github.io/word_cloud/
- Popular extras: none
