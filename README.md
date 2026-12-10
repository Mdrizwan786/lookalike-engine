# Company Lookalike Engine MVP

Python CLI tool that turns 1–20 seed company domains into a ranked, Claude-verified lookalike list using CompanyEnrich and Anthropic, cached locally in `data/cache.db`.

## Setup

1. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\activate
   ```
2. Paste your API keys in `.env`:
   ```env
   COMPANYENRICH_API_KEY=...
   ANTHROPIC_API_KEY=...
   ```
3. Add 1–20 seed companies in `data/input/seeds.csv` and optional exclusions in `data/input/exclude.csv`.

## Web UI (Streamlit)

Launch the browser UI inside `lookalike-engine` (with `.venv` activated):

```powershell
streamlit run app.py
```

The UI lets you upload/edit seeds, inspect company cards, edit ICP anchors, run `--dry-run` credit estimates, run lookalike verification, mark `good`/`bad` feedback into SQLite, and download CSVs.

## Checkpoints & CLI Usage

- Database check:
  ```powershell
  python -m engine.db
  ```
- Seed cleaning check:
  ```powershell
  python -m engine.normalize data/input/seeds.csv
  ```
- Website crawl check:
  ```powershell
  python -m engine.crawl gusto.com
  ```
- Dry-run credit estimate (free endpoints only):
  ```powershell
  python lookalike.py --seeds data/input/seeds.csv --dry-run
  ```
- Full run:
  ```powershell
  python lookalike.py --seeds data/input/seeds.csv --exclude data/input/exclude.csv
  ```
- Load `good`/`bad` marks from exported CSV back into SQLite:
  ```powershell
  python lookalike.py --feedback data/output/lookalikes_<date>.csv
  ```
- Run mocked test suite (no API credits spent):
  ```powershell
  pytest -v
  ```
