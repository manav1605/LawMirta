# LawMitra — Legal Case Explorer

LawMitra is a small, runnable research prototype for exploring similar legal case summaries from the supplied dataset.

## What this version does

- Loads the included `data/court_cases_summary.csv` file.
- Uses TF-IDF text features and nearest-neighbor search to find similar case summaries.
- Displays the case type and section strings recorded for each matching row.

## Important limitations

This repository is a **case-retrieval demonstration**, not a legal advice system and not a verified legal-section prediction model.

- Text similarity is not a probability, legal conclusion, or guarantee that two cases are legally alike.
- The `Sections` column in the source CSV contains inconsistent and sometimes malformed labels. The app displays those values exactly as stored; it does not silently repair or validate them.
- The original Colab notebook contains LegalBERT training code, but no saved fine-tuned LegalBERT model/tokenizer checkpoint was available when this repository was assembled. Therefore this app does **not** claim to run a trained LegalBERT model.
- The supplied dataset has 109 records and is too small to support strong claims about general legal prediction performance.

## Run locally

Python 3.10 or newer is recommended.

```bash
# 1. Create and activate a virtual environment (optional but recommended)
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1

# macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the app
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## Deploy from GitHub

1. Create a new public GitHub repository named `LawMitra` (or another name you prefer).
2. Upload the contents of this ZIP, preserving the folder structure.
3. Sign in to Streamlit Community Cloud.
4. Choose **Create app**, connect your GitHub repository, and select `app.py` as the main file.
5. Deploy. Streamlit will install packages from `requirements.txt`.

The repository root must contain `app.py` and `requirements.txt`. Keep the CSV at `data/court_cases_summary.csv`.

## Project structure

```text
LawMitra/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── court_cases_summary.csv
└── docs/
    └── ORIGINAL_NOTEBOOK_STATUS.md
```

## Data

The CSV contains 109 rows and three columns: `Summary`, `Case Type`, and `Sections`. It is included unchanged from the file provided for this project. Confirm you have the right to publish the dataset before making the repository public, especially if it contains copyrighted judgments or personal information.

## Disclaimer

For educational and research demonstration only. Not a substitute for advice from a qualified lawyer. Do not rely on the retrieved section strings or similarity results for legal decisions.
