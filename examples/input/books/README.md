# Example book inputs

The book ingestion pipeline (`pipelines/material_ingestion/book_pipeline.py`)
consumes **`.epub` and `.pdf`** files. Real books are intentionally **not**
committed to this repo (copyright + repo size).

To try the pipeline yourself, drop any `.epub` or `.pdf` into this directory and run:

```bash
python -m pipelines.material_ingestion.book_pipeline --input examples/input/books --test
```

`--test` parses + chunks + prints one sample chunk. It makes **no** embedding
calls and **no** database writes, so it is safe to run without any API keys or DB.

For a fully self-contained, no-dependency example of the *hierarchical chunking*
logic that this pipeline shares with the book path, see
[`structured_knowledge_sample.md`](../structured_knowledge_sample.md), which the
`structured_knowledge` pipeline can parse directly as Markdown.
