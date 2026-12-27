# huggingface.co — Finding and Using a Dataset

- `https://huggingface.co/api/datasets?search=<terms>&sort=downloads&limit=20` searches; `https://huggingface.co/datasets/<id>/raw/main/README.md` is the dataset card, with its source, licence and how it was collected and labelled
- Look before downloading, with `fetch_url` on the dataset viewer:
  - `https://datasets-server.huggingface.co/size?dataset=<id>` gives rows and bytes
  - `https://datasets-server.huggingface.co/rows?dataset=<id>&config=<config>&split=<split>&offset=0&length=20` shows rows
  - `https://datasets-server.huggingface.co/statistics?dataset=<id>&config=<config>&split=<split>` summarises each column
- `https://huggingface.co/api/datasets/<id>/parquet` lists the data as Parquet files, which pandas, Polars and DuckDB read directly; with DuckDB or Polars' lazy reading, a filter or a few columns don't need the whole file
- The viewer doesn't cover every dataset, and large ones only in part; the files themselves are under `https://huggingface.co/datasets/<id>/resolve/main/<path>`
- Read a sample of rows and labels: names and cards promise more than the data sometimes holds, and copies of the same dataset differ in cleaning, splits and label order
- Check that the provided splits don't share duplicates or entities, and that a public test set hasn't been used to train the model being evaluated
- Machine-generated text and labels are common; look for it in the card, and consider whether it matters for the use
- Record the dataset's revision with the results
