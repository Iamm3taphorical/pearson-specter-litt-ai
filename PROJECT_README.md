# Pearson Specter Litt Legal AI Workflow

Pearson Specter Litt Legal AI Workflow is a local-first toolkit for reviewing legal documents. It extracts text, indexes source passages, drafts internal summaries with citations, and learns formatting preferences from edited drafts.

The default workflow runs locally without paid services or API keys. It uses Python's standard library for text processing, retrieval, and drafting. PyMuPDF and Tesseract add PDF and image extraction when installed. OpenAI drafting and semantic embeddings are optional.

This software supports document review. It does not provide legal advice, verify legal conclusions, or replace review by a qualified professional. Included documents are synthetic examples.

## Requirements

- Python 3.10 or newer
- Dependencies from `requirements.txt`
- Optional: Tesseract OCR for scanned documents

## Quick start

From the project root, create an environment and install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m legal_ai_workflow.cli run-demo --reset
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=src python -m legal_ai_workflow.cli run-demo --reset
```

The demo processes sample documents, builds a local index, creates a draft, learns from a simulated edit, and creates an improved draft. `--reset` clears processed documents, the index, and saved preferences before running.

## Common commands

Process a file or directory:

```bash
PYTHONPATH=src python -m legal_ai_workflow.cli process sample_inputs --output-dir data/processed
```

Build or rebuild the retrieval index:

```bash
PYTHONPATH=src python -m legal_ai_workflow.cli index \
  --processed-dir data/processed \
  --index-dir data/index \
  --target-tokens 120 \
  --overlap-tokens 25
```

Draft a memo from retrieved evidence:

```bash
PYTHONPATH=src python -m legal_ai_workflow.cli draft \
  "Summarize the title and notice issues supported by the documents." \
  --index-dir data/index \
  --preferences data/preferences.json \
  --output sample_outputs/custom_draft.md \
  --evidence-output sample_outputs/custom_evidence.json \
  --no-llm
```

Learn preferences from an operator edit:

```bash
PYTHONPATH=src python -m legal_ai_workflow.cli feedback \
  --original sample_outputs/baseline_draft.md \
  --edited sample_outputs/operator_edited_draft.md \
  --preferences data/preferences.json
```

Run the regression suite:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

In PowerShell, set `$env:PYTHONPATH = "src"` once in the current terminal before running these commands.

## Optional capabilities

### PDF and image extraction

PyMuPDF and Pillow are listed in `requirements.txt`. Install the Tesseract OCR executable and add it to `PATH` to extract text from scanned PDFs and images. When OCR is unavailable or fails, the processor records a warning and low extraction confidence; use `--min-confidence` when drafting to filter low-confidence results.

### OpenAI drafting

Set `OPENAI_API_KEY` and optionally `OPENAI_MODEL` in the environment, then run `draft` without `--no-llm`. Retrieved source passages are sent to the configured model. If the call fails, the workflow uses its local evidence-grounded generator.

### Semantic retrieval

Install the optional package and build the index with the same model configuration when querying it:

```bash
python -m pip install sentence-transformers
PYTHONPATH=src python -m legal_ai_workflow.cli index \
  --processed-dir data/processed \
  --index-dir data/index \
  --embedding-model sentence-transformers \
  --embedding-model-name all-MiniLM-L6-v2
```

### Local REST API

Build an index, then start the API:

```bash
PYTHONPATH=src python -m legal_ai_workflow.api --port 8000
```

The API listens on `127.0.0.1` and provides `GET /health`, `POST /draft`, and `POST /feedback`. The draft endpoint accepts JSON such as `{"query":"Summarize title risks","top_k":6,"use_llm":false}`. The feedback endpoint accepts paths to the original and edited draft files.

## Project structure

```text
src/legal_ai_workflow/  Processing, retrieval, drafting, feedback, CLI, and API
sample_inputs/          Synthetic text, PDF, and image documents
sample_outputs/         Example drafts and evidence maps
tests/                  Workflow regression tests
data/                   Processed documents, local index, and preferences
```

## Known limitations

- OCR and extraction confidence are heuristic and need human review, especially for scans and handwriting.
- Retrieval uses local TF-IDF by default; larger corpora may benefit from semantic retrieval and reranking.
- The local draft generator is extractive and may be less polished than an optional LLM draft.
- Preferences are stored locally in one shared file and are not separated by user or matter.
- The REST API is intended for local use and does not provide authentication or file uploads.
