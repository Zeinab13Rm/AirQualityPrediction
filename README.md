# PAI CA 2 Air Quality Group Project

Programming for AI terminal assessment, National College of Ireland.

## Setup

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The project uses a single SQLite database at `data/project.db`. It is not committed; each pipeline step creates or updates it.

## Repository layout

```
src/
  acquisition/   scripts that fetch source data and store it raw in the database
  processing/    cleaning, validation and feature building
docs/            notes on each data source
data/            local database (ignored by git)
```
