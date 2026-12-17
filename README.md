# AURA Multimodal RAG Test

A small Python test program for retrieving information from CSV/TSV files,
Excel/HTML tables, and images.

## Features

- Row-level table indexing
- Table schema and row chunks
- Image metadata indexing
- Optional OCR with Tesseract
- Optional image-to-text vision model
- TF-IDF retrieval suitable for an initial local test
- Grounded answer generation through the Paderborn AI gateway
- JSON retrieval evaluation with Hit@1 and Hit@K

## Setup

```powershell
cd C:\Users\Kyo\Desktop\test
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
```

Create a local `.env` file in the project directory and add your gateway key:

```text
API_KEY=your-gateway-key
```

The application loads `.env` from the project directory; `.env` is ignored by
Git. Never commit or share it.

The default chat model is `gwdg.qwen3.5-397b-a17b`. Override it by setting
`AURA_MODEL`; the gateway URL can be overridden with `AURA_GATEWAY_URL`.

To use gateway embeddings, configure an embedding model supported by your
gateway:

```text
AURA_RETRIEVAL_MODE=embeddings
AURA_EMBEDDING_MODEL=your-gateway-embedding-model
```

Or pass `--retrieval-mode embeddings --embedding-model MODEL_NAME` on the
command line. Without this setting, the prototype uses TF-IDF. Embedding model names
and availability depend on the gateway configuration provided to your team.

To enable OCR, install a Tesseract binary on the system and add it to `PATH`.
To enable vision descriptions, install `requirements-optional.txt` and pass
a compatible image-to-text model:

```powershell
python aura_rag.py C:\path\to\images --vision-model Salesforce/blip-image-captioning-base
```

## Run

```powershell
python aura_rag.py C:\path\to\documents -q "Who signed the invoice?"
python aura_rag.py C:\path\to\documents --query "Which item has 4 units?" --top-k 3
python aura_rag.py C:\path\to\documents --ask "Which item has 4 units?"
python aura_rag.py --select-image --ask "What text is visible in this image?"
python aura_rag.py C:\path\to\documents --evaluate evaluation.json
python aura_rag.py C:\path\to\documents --evaluate evaluation.json --compare-retrieval --embedding-model MODEL_NAME
python aura_rag.py C:\path\to\documents --evaluate evaluation.json --evaluate-answers
python aura_rag.py C:\path\to\images --describe-images --query "Find a blue river"
```

`--select-image` opens a file picker for one image. You can use it with
`--ask` to ask a question about the selected image or `--query` to inspect
retrieved image text. When `--ask` retrieves an image, the image itself and
retrieved text are included in the gateway request. The gateway model must
support image input.
For image folders, `--describe-images` creates searchable visual captions
through the gateway before retrieval; this makes one gateway request per image.

`--query` only displays retrieved chunks and does not need the gateway.
`--ask` retrieves relevant text and sends that context to the configured chat
model to generate an answer. For image chunks, it also sends the corresponding
image file to the gateway as an image input.

When using `--query`, `--ask`, or `--evaluate`, the program appends each run to
one JSON report (`results/rag-results.json`) and one CSV table
(`results/rag-results.csv`). The JSON file is an array of versioned reports with run IDs. Writes are
serialized across concurrent runs; older CSV headers are extended while
preserving existing rows. The CSV has one row per retrieved chunk and appends
new rows without replacing earlier ones.
Use `--output-dir C:\path\to\folder` to choose another output directory.
The result files contain retrieved source text and model answers; keep them
private if your source data is sensitive. They are not committed by default.

Evaluation reports Hit@1, Hit@K, Recall@K, MRR, and Hit@K by expected modality.
To compare retrieval backends, provide an embedding model with
`--compare-retrieval`. Add `expected_answer_contains` to an evaluation case
and use `--evaluate-answers` to generate an answer and check that all listed
phrases appear (case-insensitive substring matching).

## Evaluation format

```json
{
  "top_k": 5,
  "cases": [
    {
      "query": "Which item has 4 units?",
      "expected_source_ids": ["inventory.csv:inventory.csv:row-1"],
      "expected_modalities": ["table"],
      "expected_answer_contains": ["4"]
    }
  ]
}
```

For directories, chunk IDs include the relative file path to avoid collisions
when two folders contain the same filename. Excel and HTML IDs also include
the sheet/table name. `.xls` input uses `xlrd`; `.xlsx` uses `openpyxl`.
