# kaggle.com — Datasets Catalog

**Finding and downloading**
- The API answers some requests without an account, through `fetch_url`:
  - `https://www.kaggle.com/api/v1/datasets/list?search=<terms>&sortBy=votes` searches, and gives each dataset's `ref` (`owner/name`)
  - `https://www.kaggle.com/api/v1/datasets/view/<owner>/<name>` gives its description, licence, size, usability, versions and last update
  - `https://www.kaggle.com/api/v1/datasets/download/<owner>/<name>` downloads it as a zip file
- Check the size before downloading, and ask the user to download it when a request is refused or the dataset needs an account
- The same data often exists closer to its source — a statistics office, UCI, OpenML, the Hugging Face Hub — in a better documented or more recent form

**Judging it**
- Anyone can upload: establish who collected the data, how, when and why before trusting it; the uploader is often not the author
- The usability score measures how complete the documentation is, and votes measure popularity; neither measures whether the values are right
- The license says what the uploader claims; for anything beyond practice, confirm it at the original source, and look for personal data that shouldn't be there
- Many popular datasets are synthetic, scraped or heavily cleaned, sometimes without saying so: implausibly tidy distributions, no missing values, and features unrelated to each other are signs; conclusions from them don't transfer to the real world
- Several versions can exist under one listing — record the version used, and check for schema or label changes before assuming a copy matches what a notebook expects
- Read the notebooks attached to a dataset for known problems, not only for solutions
