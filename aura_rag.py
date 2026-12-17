from __future__ import annotations

import argparse
import base64
import csv
from datetime import datetime
import importlib.util
import json
import mimetypes
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    chunk_id: str
    modality: str
    source: str
    text: str
    metadata: dict


class ModalityLoader:
    def __init__(self, vision_model: str | None = None):
        self.vision_model = vision_model
        self._vision_pipeline = None

    def load(self, path: Path) -> list[Chunk]:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return self._load_csv(path)
        if suffix in {".tsv"}:
            return self._load_delimited(path, "\t")
        if suffix in {".xlsx", ".xls"}:
            return self._load_excel(path)
        if suffix in {".html", ".htm"}:
            return self._load_html(path)
        if suffix in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}:
            return self._load_image(path)
        return []

    def _load_csv(self, path: Path) -> list[Chunk]:
        try:
            frame = pd.read_csv(path)
        except pd.errors.ParserError:
            frame = pd.read_csv(path, engine="python")
        return self._frame_chunks(frame, path)

    def _load_delimited(self, path: Path, separator: str) -> list[Chunk]:
        frame = pd.read_csv(path, sep=separator)
        return self._frame_chunks(frame, path)

    def _load_excel(self, path: Path) -> list[Chunk]:
        chunks: list[Chunk] = []
        for sheet_name, frame in pd.read_excel(path, sheet_name=None).items():
            chunks.extend(
                self._frame_chunks(frame, path, sheet_name=sheet_name)
            )
        return chunks

    def _load_html(self, path: Path) -> list[Chunk]:
        chunks: list[Chunk] = []
        for table_index, frame in enumerate(
            pd.read_html(path, flavor="lxml")
        ):
            chunks.extend(
                self._frame_chunks(
                    frame, path, sheet_name=f"table-{table_index + 1}"
                )
            )
        return chunks

    def _frame_chunks(
        self,
        frame: pd.DataFrame,
        path: Path,
        sheet_name: str | None = None,
    ) -> list[Chunk]:
        frame = frame.fillna("")
        columns = [str(column) for column in frame.columns]
        location = sheet_name or path.name
        chunks: list[Chunk] = []

        schema_text = (
            f"Table in {path.name}"
            + (f", sheet {sheet_name}" if sheet_name else "")
            + ". Columns: "
            + ", ".join(columns)
            + f". Rows: {len(frame)}."
        )
        chunks.append(
            Chunk(
                chunk_id=f"{path.name}:{location}:schema",
                modality="table",
                source=str(path),
                text=schema_text,
                metadata={
                    "columns": columns,
                    "row_count": len(frame),
                    "location": location,
                },
            )
        )

        for index, row in frame.iterrows():
            pairs = [f"{column}: {row[column]}" for column in frame.columns]
            chunks.append(
                Chunk(
                    chunk_id=f"{path.name}:{location}:row-{index}",
                    modality="table",
                    source=str(path),
                    text=f"Table {location}; " + "; ".join(pairs),
                    metadata={
                        "columns": columns,
                        "row": int(index),
                        "location": location,
                    },
                )
            )
        return chunks

    def _load_image(self, path: Path) -> list[Chunk]:
        if not importlib.util.find_spec("pytesseract"):
            ocr_text = ""
            ocr_error = "pytesseract is not installed"
        else:
            try:
                import pytesseract

                ocr_text = pytesseract.image_to_string(str(path)).strip()
                ocr_error = ""
            except Exception as exc:
                ocr_text = ""
                ocr_error = f"OCR unavailable: {exc}"

        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode
            try:
                exif = dict(image.getexif())
            except Exception:
                exif = {}

        vision_caption = ""
        vision_error = ""
        if self.vision_model:
            try:
                if self._vision_pipeline is None:
                    from transformers import pipeline

                    self._vision_pipeline = pipeline(
                        "image-to-text",
                        model=self.vision_model,
                    )
                result = self._vision_pipeline(str(path))
                if isinstance(result, list) and result:
                    vision_caption = str(result[0].get("generated_text", "")).strip()
            except Exception as exc:
                vision_error = f"Vision unavailable: {exc}"

        filename_words = " ".join(
            word for word in path.stem.replace("_", " ").replace("-", " ").split()
        )
        text_parts = [f"Image file {path.name}.", f"Filename description: {filename_words}."]
        if ocr_text:
            text_parts.append(f"OCR text: {ocr_text}")
        if vision_caption:
            text_parts.append(f"Vision description: {vision_caption}")
        if ocr_error:
            text_parts.append(ocr_error)
        if vision_error:
            text_parts.append(vision_error)

        return [
            Chunk(
                chunk_id=f"{path.name}:image",
                modality="image",
                source=str(path),
                text=" ".join(text_parts),
                metadata={
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "ocr_text": ocr_text,
                    "ocr_error": ocr_error,
                    "vision_description": vision_caption,
                    "vision_error": vision_error,
                    "exif_tag_count": len(exif),
                },
            )
        ]


class RAGIndex:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.vectors = None

    def add(self, chunks: Sequence[Chunk]) -> None:
        self.chunks.extend(chunks)

    def build(self) -> None:
        texts = [chunk.text for chunk in self.chunks]
        if not texts:
            self.vectorizer = None
            self.vectors = None
            return
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self.vectors = self.vectorizer.fit_transform(texts)

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if not self.chunks or self.vectorizer is None or self.vectors is None:
            return []
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.vectors).ravel()
        ranked = np.argsort(-scores)[:top_k]
        return [(self.chunks[int(index)], float(scores[int(index)])) for index in ranked]


def discover_inputs(directory: Path) -> list[Path]:
    supported = {
        ".csv", ".tsv", ".xlsx", ".xls", ".html", ".htm",
        ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp",
    }
    if directory.is_file():
        return [directory] if directory.suffix.lower() in supported else []
    if not directory.exists():
        raise FileNotFoundError(directory)
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in supported
    )


def select_image_file() -> Path | None:
    from tkinter import Tk, filedialog

    root = Tk()
    try:
        root.withdraw()
        selected = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                (
                    "Image files",
                    "*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp",
                ),
                ("All files", "*.*"),
            ],
        )
    finally:
        root.destroy()
    return Path(selected) if selected else None


def resolve_input_path(
    input_path: Path | None,
    use_image_picker: bool,
) -> Path | None:
    if input_path is not None and use_image_picker:
        raise ValueError("Provide an input path or use --select-image, not both.")
    if use_image_picker:
        return select_image_file()
    return input_path


def load_corpus(
    paths: Iterable[Path],
    vision_model: str | None = None,
) -> list[Chunk]:
    loader = ModalityLoader(vision_model=vision_model)
    chunks: list[Chunk] = []
    for path in paths:
        try:
            found = loader.load(path)
            chunks.extend(found)
            print(f"Loaded {len(found)} chunk(s) from {path}", file=sys.stderr)
        except Exception as exc:
            print(f"Skipped {path}: {exc}", file=sys.stderr)
    return chunks


def evaluate(index: RAGIndex, evaluation_file: Path) -> dict:
    with evaluation_file.open("r", encoding="utf-8") as handle:
        cases = json.load(handle)

    results = []
    hits_at_1 = 0
    hits_at_k = 0
    k = int(cases.get("top_k", 5))

    for case in cases["cases"]:
        hits = case.get("expected_source_ids", [])
        matches = index.search(case["query"], top_k=k)
        source_ids = [chunk.chunk_id for chunk, _ in matches]
        hit_at_1 = bool(hits and any(expected in source_ids[:1] for expected in hits))
        hit_at_k = bool(hits and any(expected in source_ids for expected in hits))
        hits_at_1 += int(hit_at_1)
        hits_at_k += int(hit_at_k)
        results.append({
            "query": case["query"],
            "hit_at_1": hit_at_1,
            "hit_at_k": hit_at_k,
            "retrieved": [
                {"chunk_id": chunk.chunk_id, "score": score}
                for chunk, score in matches
            ],
        })

    count = len(results)
    return {
        "case_count": count,
        "hit_at_1": hits_at_1 / count if count else 0.0,
        "hit_at_k": hits_at_k / count if count else 0.0,
        "top_k": k,
        "results": results,
    }


def serialize_match(chunk: Chunk, score: float) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "modality": chunk.modality,
        "source": Path(chunk.source).name,
        "score": score,
        "text": chunk.text,
        "metadata": chunk.metadata,
    }


def save_result_files(report: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone()
    timestamp_text = timestamp.isoformat(timespec="seconds")
    stored_report = {**report, "generated_at": timestamp_text}
    json_path = output_dir / "rag-results.json"
    csv_path = output_dir / "rag-results.csv"

    if json_path.exists():
        existing_reports = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(existing_reports, list):
            raise ValueError(f"{json_path} must contain a JSON array of reports.")
    else:
        existing_reports = []
    existing_reports.append(stored_report)

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_dir,
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(existing_reports, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary_path, json_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    fields = [
        "generated_at",
        "query",
        "answer",
        "chunk_id",
        "modality",
        "source",
        "score",
        "text",
        "metadata",
        "hit_at_1",
        "hit_at_k",
    ]
    rows = []
    for match in stored_report.get("retrieved", []):
        rows.append({
            "generated_at": timestamp_text,
            "query": stored_report.get("query", ""),
            "answer": stored_report.get("answer", ""),
            "chunk_id": match.get("chunk_id", ""),
            "modality": match.get("modality", ""),
            "source": match.get("source", ""),
            "score": match.get("score", ""),
            "text": match.get("text", ""),
            "metadata": json.dumps(match.get("metadata", {}), ensure_ascii=False),
        })

    evaluation = stored_report.get("evaluation")
    if evaluation:
        for case in evaluation.get("results", []):
            for match in case.get("retrieved", []):
                rows.append({
                    "generated_at": timestamp_text,
                    "query": case.get("query", ""),
                    "chunk_id": match.get("chunk_id", ""),
                    "score": match.get("score", ""),
                    "hit_at_1": case.get("hit_at_1", ""),
                    "hit_at_k": case.get("hit_at_k", ""),
                })

    if not rows:
        rows.append({
            "generated_at": timestamp_text,
            "query": stored_report.get("query", ""),
            "answer": stored_report.get("answer", ""),
        })

    needs_header = not csv_path.exists() or csv_path.stat().st_size == 0
    encoding = "utf-8-sig" if needs_header else "utf-8"
    with csv_path.open("a", newline="", encoding=encoding) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path


def generate_answer(
    client,
    model: str,
    query: str,
    matches: Sequence[tuple[Chunk, float]],
) -> str:
    context = "\n\n".join(
        (
            f"[{chunk.chunk_id}] modality={chunk.modality}; "
            f"source={Path(chunk.source).name}; relevance={score:.3f}\n{chunk.text}"
        )
        for chunk, score in matches
    )
    user_prompt = (
        f"Question:\n{query}\n\n"
        f"Retrieved context:\n{context or '(No matching context found.)'}"
    )
    image_paths = list(dict.fromkeys(
        Path(chunk.source)
        for chunk, _ in matches
        if chunk.modality == "image"
    ))
    user_content: str | list[dict] = user_prompt
    if image_paths:
        user_content = [{"type": "text", "text": user_prompt}]
        for image_path in image_paths:
            mime_type, _ = mimetypes.guess_type(image_path.name)
            if not mime_type or not mime_type.startswith("image/"):
                raise ValueError(f"Cannot determine image type for {image_path}.")
            encoded_image = base64.b64encode(image_path.read_bytes()).decode("ascii")
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{encoded_image}",
                },
            })

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question using the supplied retrieved "
                    "context and any attached images. Inspect attached images "
                    "when asked about their visual contents. If the answer is "
                    "not supported by the context or images, say so. Cite "
                    "supporting chunk IDs in square brackets."
                ),
            },
            {
                "role": "user",
                "content": user_content,
            },
        ],
    )
    answer = completion.choices[0].message.content
    if not answer:
        raise RuntimeError("The AI gateway returned an empty answer.")
    return answer


def create_gateway_client(dotenv_path: Path | None = None):
    load_dotenv(dotenv_path or Path(__file__).with_name(".env"))
    api_key = os.environ.get("API_KEY")
    if not api_key:
        raise RuntimeError(
            "API_KEY is not set. Set it in your environment before using --ask."
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The OpenAI Python SDK is required for --ask. "
            "Install dependencies with: python -m pip install -r requirements.txt"
        ) from exc

    return OpenAI(
        api_key=api_key,
        base_url=os.environ.get(
            "AURA_GATEWAY_URL",
            "https://ai-gateway.uni-paderborn.de/v1",
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AURA multimodal RAG test program"
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        help="File or directory to index",
    )
    parser.add_argument(
        "--select-image",
        action="store_true",
        help="Choose an image using the native file picker",
    )
    parser.add_argument("--query", "-q", help="Run a single retrieval query")
    parser.add_argument(
        "--ask",
        help="Retrieve context and generate a grounded answer through the AI gateway",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("AURA_MODEL", "gwdg.qwen3.5-397b-a17b"),
        help="Gateway chat model (default: AURA_MODEL or gwdg.qwen3.5-397b-a17b)",
    )
    parser.add_argument("--top-k", "-k", type=int, default=5)
    parser.add_argument("--evaluate", type=Path, help="JSON evaluation cases")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("results"),
        help="Directory for timestamped JSON and CSV results (default: results)",
    )
    parser.add_argument(
        "--vision-model",
        help="Optional Hugging Face image-to-text model",
    )
    args = parser.parse_args()

    try:
        input_path = resolve_input_path(args.input, args.select_image)
    except ValueError as exc:
        parser.error(str(exc))
    if input_path is None:
        if args.select_image:
            parser.exit(0, "Image selection cancelled.\n")
        parser.error("Provide an input path or use --select-image.")

    paths = discover_inputs(input_path)
    chunks = load_corpus(paths, vision_model=args.vision_model)
    index = RAGIndex()
    index.add(chunks)
    index.build()

    print(
        json.dumps(
            {
                "indexed_chunks": len(chunks),
                "modalities": sorted(
                    {chunk.modality for chunk in chunks}
                ),
                "files": len(paths),
            },
            indent=2,
        )
    )

    query = args.ask or args.query
    answer = None
    matches = []
    if args.query or args.ask:
        matches = index.search(query, top_k=args.top_k)
        if args.ask:
            answer = generate_answer(
                create_gateway_client(),
                model=args.model,
                query=query,
                matches=matches,
            )
            print(json.dumps({"answer": answer}, ensure_ascii=False, indent=2))
        if args.query:
            print(json.dumps(
                [serialize_match(chunk, score) for chunk, score in matches],
                ensure_ascii=False,
                indent=2,
            ))

    evaluation_report = None
    if args.evaluate:
        evaluation_report = evaluate(index, args.evaluate)
        print(json.dumps(evaluation_report, ensure_ascii=False, indent=2))

    if args.query or args.ask or args.evaluate:
        report = {
            "input_files": [path.name for path in paths],
            "indexed_chunks": len(chunks),
            "modalities": sorted({chunk.modality for chunk in chunks}),
            "query": query,
            "answer": answer,
            "retrieved": [
                serialize_match(chunk, score) for chunk, score in matches
            ],
            "evaluation": evaluation_report,
        }
        json_path, csv_path = save_result_files(report, args.output_dir)
        print(f"Saved JSON results: {json_path}")
        print(f"Saved CSV results: {csv_path}")


if __name__ == "__main__":
    main()
