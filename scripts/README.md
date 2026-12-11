# Scripts

Run from the repo root, for example:

```bash
uv run python -m scripts.inspect_data_row
```

- `inspect_data_row.py`: runs a small CPU-only job that reads one training row from
  cluster storage and decodes it with the course SentencePiece tokenizer.
