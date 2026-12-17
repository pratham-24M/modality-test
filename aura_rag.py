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
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from filelock import FileLock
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

    def load(self, path: Path, source_id: str | None = None) -> list[Chunk]:
        source_id = source_id or path.name
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return self._load_csv(path, source_id)
        if suffix in {".tsv"}:
            return self._load_delimited(path, "\t", source_id)
        if suffix in {".xlsx", ".xls"}:
            return self._load_excel(path, source_id)
        if suffix in {".html", ".htm"}:
            return self._load_html(path, source_id)
        if suffix in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}:
            return self._load_image(path, source_id)
        return []

    def _load_csv(self, path: Path, source_id: str) -> list[Chunk]:
        try:
            frame = pd.read_csv(path)
        except pd.errors.ParserError:
            frame = pd.read_csv(path, engine="python")
        return self._frame_chunks(frame, path, source_id)

    def _load_delimited(
        self,
        path: Path,
        separator: str,
        source_id: str,
    ) -> list[Chunk]:
        frame = pd.read_csv(path, sep=separator)
        return self._frame_chunks(frame, path, source_id)

    def _load_excel(self, path: Path, source_id: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        for sheet_name, frame in pd.read_excel(path, sheet_name=None).items():
            chunks.extend(
                self._frame_chunks(
                    frame, path, source_id, sheet_name=sheet_name
                )
            )
        return chunks

    def _load_html(self, path: Path, source_id: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        for table_index, frame in enumerate(
            pd.read_html(path, flavor="lxml")
        ):
            chunks.extend(
                self._frame_chunks(
                    frame,
                    path,
                    source_id,
                    sheet_name=f"table-{table_index + 1}",
                )
            )
        return chunks

    def _frame_chunks(
        self,
        frame: pd.DataFrame,
        path: Path,
        source_id: str,
        sheet_name: str | None = None,
    ) -> list[Chunk]:
        frame = frame.fillna("")
        columns = [str(column) for column in frame.columns]
        location = sheet_name or source_id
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
                chunk_id=f"{source_id}:{location}:schema",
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
                    chunk_id=f"{source_id}:{location}:row-{index}",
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

    def _load_image(self, path: Path, source_id: str) -> list[Chunk]:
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
                chunk_id=f"{source_id}:image",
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
    def __init__(
        self,
        embedding_client=None,
        embedding_model: str | None = None,
    ):
        if (embedding_client is None) != (embedding_model is None):
            raise ValueError(
                "Embedding retrieval requires both a client and a model."
            )
        self.embedding_client = embedding_client
        self.embedding_model = embedding_model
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
        if self.embedding_model:
            embeddings = []
            batch_size = 64
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                response = self.embedding_client.embeddings.create(
                    model=self.embedding_model,
                    input=batch,
                )
                ordered_data = sorted(
                    response.data,
                    key=lambda item: getattr(item, "index", 0),
                )
                if len(ordered_data) != len(batch):
                    raise RuntimeError(
                        "Embedding gateway returned an unexpected number "
                        "of vectors."
                    )
                embeddings.extend(item.embedding for item in ordered_data)
            self.vectors = np.asarray(embeddings, dtype=float)
            self.vectorizer = None
            return

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self.vectors = self.vectorizer.fit_transform(texts)

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if not self.chunks or self.vectors is None:
            return []
        if self.embedding_model:
            response = self.embedding_client.embeddings.create(
                model=self.embedding_model,
                input=[query],
            )
            if len(response.data) != 1:
                raise RuntimeError(
                    "Embedding gateway returned an unexpected number "
                    "of query vectors."
                )
            query_vector = np.asarray(
                [response.data[0].embedding],
                dtype=float,
            )
        elif self.vectorizer is not None:
            query_vector = self.vectorizer.transform([query])
        else:
            raise RuntimeError("The retrieval index has not been built.")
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
    source_root: Path | None = None,
    load_errors: list[dict] | None = None,
) -> list[Chunk]:
    loader = ModalityLoader(vision_model=vision_model)
    chunks: list[Chunk] = []
    for path in paths:
        try:
            source_id = path.name
            if source_root is not None and source_root.is_dir():
                source_id = path.resolve().relative_to(
                    source_root.resolve()
                ).as_posix()
            found = loader.load(path, source_id=source_id)
            for chunk in found:
                chunk.metadata["source_id"] = source_id
            chunks.extend(found)
            print(f"Loaded {len(found)} chunk(s) from {path}", file=sys.stderr)
        except Exception as exc:
            print(f"Skipped {path}: {exc}", file=sys.stderr)
            if load_errors is not None:
                load_errors.append({
                    "source": path.name,
                    "error": str(exc),
                })
    return chunks


def image_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(image_path.name)
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError(f"Cannot determine image type for {image_path}.")
    encoded_image = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded_image}"


def describe_image_with_gateway(client, model: str, image_path: Path) -> str:
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Describe the visible contents of the image concisely "
                    "and factually for use in search."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image for search."},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url(image_path)},
                    },
                ],
            },
        ],
    )
    description = completion.choices[0].message.content
    if not description:
        raise RuntimeError(f"The gateway returned no caption for {image_path.name}.")
    return description.strip()


def add_gateway_image_descriptions(
    chunks: Sequence[Chunk],
    client,
    model: str,
) -> None:
    for chunk in chunks:
        if chunk.modality != "image":
            continue
        description = describe_image_with_gateway(
            client,
            model,
            Path(chunk.source),
        )
        chunk.metadata["gateway_vision_description"] = description
        chunk.text = f"{chunk.text} Vision description: {description}"


def include_selected_image(
    matches: list[tuple[Chunk, float]],
    chunks: Sequence[Chunk],
    selected_path: Path | None,
) -> list[tuple[Chunk, float]]:
    if selected_path is None:
        return matches
    selected_resolved = selected_path.resolve()
    if any(Path(chunk.source).resolve() == selected_resolved for chunk, _ in matches):
        return matches
    selected_chunk = next(
        (
            chunk for chunk in chunks
            if chunk.modality == "image"
            and Path(chunk.source).resolve() == selected_resolved
        ),
        None,
    )
    if selected_chunk is not None:
        matches.append((selected_chunk, 0.0))
    return matches


def evaluate(
    index: RAGIndex,
    evaluation_file: Path,
    answer_generator: Callable[[str, Sequence[tuple[Chunk, float]]], str] | None = None,
) -> dict:
    with evaluation_file.open("r", encoding="utf-8") as handle:
        cases = json.load(handle)

    results = []
    hits_at_1 = 0
    hits_at_k = 0
    total_recall_at_k = 0.0
    total_reciprocal_rank = 0.0
    answer_cases = 0
    answer_hits = 0
    modality_counts: dict[str, dict[str, int]] = {}
    k = int(cases.get("top_k", 5))
    chunks_by_id = {chunk.chunk_id: chunk for chunk in index.chunks}

    for case in cases["cases"]:
        hits = case.get("expected_source_ids", [])
        matches = index.search(case["query"], top_k=k)
        source_ids = [chunk.chunk_id for chunk, _ in matches]
        hit_at_1 = bool(hits and any(expected in source_ids[:1] for expected in hits))
        hit_at_k = bool(hits and any(expected in source_ids for expected in hits))
        recalled = [expected for expected in hits if expected in source_ids]
        recall_at_k = len(recalled) / len(hits) if hits else 0.0
        reciprocal_rank = next(
            (1 / rank for rank, source_id in enumerate(source_ids, 1) if source_id in hits),
            0.0,
        )
        hits_at_1 += int(hit_at_1)
        hits_at_k += int(hit_at_k)
        total_recall_at_k += recall_at_k
        total_reciprocal_rank += reciprocal_rank
        expected_modalities = set(case.get("expected_modalities", []))
        if not expected_modalities:
            expected_modalities = {
                chunks_by_id[source_id].modality
                for source_id in hits
                if source_id in chunks_by_id
            }
        for modality in expected_modalities:
            metrics = modality_counts.setdefault(
                modality, {"cases": 0, "hits_at_k": 0}
            )
            metrics["cases"] += 1
            modality_hits = [
                source_id
                for source_id in hits
                if source_id in chunks_by_id
                and chunks_by_id[source_id].modality == modality
            ]
            if any(source_id in source_ids for source_id in modality_hits):
                metrics["hits_at_k"] += 1
        expected_answer = case.get("expected_answer_contains", [])
        if isinstance(expected_answer, str):
            expected_answer = [expected_answer]
        generated_answer = None
        answer_match = None
        if expected_answer and answer_generator is not None:
            generated_answer = answer_generator(case["query"], matches)
            answer_match = all(
                expected.lower() in generated_answer.lower()
                for expected in expected_answer
            )
            answer_cases += 1
            answer_hits += int(answer_match)
        results.append({
            "query": case["query"],
            "hit_at_1": hit_at_1,
            "hit_at_k": hit_at_k,
            "recall_at_k": recall_at_k,
            "reciprocal_rank": reciprocal_rank,
            "expected_modalities": sorted(expected_modalities),
            "answer": generated_answer,
            "answer_match": answer_match,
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
        "recall_at_k": total_recall_at_k / count if count else 0.0,
        "mrr": total_reciprocal_rank / count if count else 0.0,
        "answer_case_count": answer_cases,
        "answer_accuracy": answer_hits / answer_cases if answer_cases else None,
        "modality_hit_at_k": {
            modality: (
                metrics["hits_at_k"] / metrics["cases"]
                if metrics["cases"]
                else 0.0
            )
            for modality, metrics in modality_counts.items()
        },
        "top_k": k,
        "results": results,
    }


def serialize_match(chunk: Chunk, score: float) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "modality": chunk.modality,
        "source": chunk.metadata.get("source_id", Path(chunk.source).name),
        "score": score,
        "text": chunk.text,
        "metadata": chunk.metadata,
    }


def save_result_files(report: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output_dir / ".rag-results.lock"), timeout=30):
        return _save_result_files_locked(report, output_dir)


def _save_result_files_locked(report: dict, output_dir: Path) -> tuple[Path, Path]:
    timestamp_text = datetime.now().astimezone().isoformat(timespec="seconds")
    stored_report = {
        **report,
        "schema_version": 1,
        "run_id": uuid.uuid4().hex,
        "generated_at": timestamp_text,
    }
    json_path = output_dir / "rag-results.json"
    csv_path = output_dir / "rag-results.csv"

    if json_path.exists():
        existing_reports = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(existing_reports, list):
            raise ValueError(f"{json_path} must contain a JSON array of reports.")
    else:
        existing_reports = []
    existing_reports.append(stored_report)

    fields = [
        "schema_version",
        "run_id",
        "generated_at",
        "retrieval_mode",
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
        "reciprocal_rank",
        "answer_match",
        "retrieval_backend",
    ]
    existing_rows = []
    if csv_path.exists() and csv_path.stat().st_size:
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            existing_fields = reader.fieldnames
            if not existing_fields:
                raise ValueError(f"{csv_path} does not have a CSV header.")
            existing_rows = list(reader)
        fields.extend(field for field in existing_fields if field not in fields)
        if existing_fields != fields:
            _rewrite_csv(csv_path, fields, existing_rows)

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

    rows = []
    for match in stored_report.get("retrieved", []):
        rows.append({
            "schema_version": stored_report["schema_version"],
            "run_id": stored_report["run_id"],
            "generated_at": timestamp_text,
            "retrieval_mode": stored_report.get("retrieval_mode", ""),
            "query": stored_report.get("query", ""),
            "answer": stored_report.get("answer", ""),
            "chunk_id": match.get("chunk_id", ""),
            "modality": match.get("modality", ""),
            "source": match.get("source", ""),
            "score": match.get("score", ""),
            "text": match.get("text", ""),
            "metadata": json.dumps(match.get("metadata", {}), ensure_ascii=False),
            "retrieval_backend": stored_report.get("retrieval_mode", ""),
        })

    evaluation = stored_report.get("evaluation")
    if evaluation:
        comparison = evaluation.get("retrieval_comparison")
        if comparison:
            evaluations = list(comparison.items())
        else:
            evaluations = [(stored_report.get("retrieval_mode", ""), evaluation)]
        for retrieval_mode, variant in evaluations:
            for case in variant.get("results", []):
                for match in case.get("retrieved", []):
                    rows.append({
                        "schema_version": stored_report["schema_version"],
                        "run_id": stored_report["run_id"],
                        "generated_at": timestamp_text,
                        "retrieval_mode": retrieval_mode,
                        "query": case.get("query", ""),
                        "answer": case.get("answer", ""),
                        "chunk_id": match.get("chunk_id", ""),
                        "score": match.get("score", ""),
                        "hit_at_1": case.get("hit_at_1", ""),
                        "hit_at_k": case.get("hit_at_k", ""),
                        "reciprocal_rank": case.get("reciprocal_rank", ""),
                        "answer_match": case.get("answer_match", ""),
                        "retrieval_backend": retrieval_mode,
                    })

    if not rows:
        rows.append({
            "schema_version": stored_report["schema_version"],
            "run_id": stored_report["run_id"],
            "generated_at": timestamp_text,
            "retrieval_mode": stored_report.get("retrieval_mode", ""),
            "query": stored_report.get("query", ""),
            "answer": stored_report.get("answer", ""),
        })

    needs_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8-sig" if needs_header else "utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path


def _rewrite_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8-sig",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def generate_answer(
    client,
    model: str,
    query: str,
    matches: Sequence[tuple[Chunk, float]],
) -> str:
    context = "\n\n".join(
        (
            f"[{chunk.chunk_id}] modality={chunk.modality}; "
            f"source={chunk.metadata.get('source_id', Path(chunk.source).name)}; "
            f"relevance={score:.3f}\n{chunk.text}"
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
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": image_data_url(image_path),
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
    load_dotenv(Path(__file__).with_name(".env"))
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
    parser.add_argument(
        "--retrieval-mode",
        choices=("tfidf", "embeddings"),
        default=os.environ.get("AURA_RETRIEVAL_MODE", "tfidf"),
        help="Retrieval backend (default: AURA_RETRIEVAL_MODE or tfidf)",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.environ.get("AURA_EMBEDDING_MODEL"),
        help="Gateway embedding model (or set AURA_EMBEDDING_MODEL)",
    )
    parser.add_argument(
        "--compare-retrieval",
        action="store_true",
        help="Compare TF-IDF and gateway embeddings on --evaluate cases",
    )
    parser.add_argument(
        "--describe-images",
        action="store_true",
        help="Caption every input image through the gateway before indexing",
    )
    parser.add_argument(
        "--evaluate-answers",
        action="store_true",
        help="Generate answers for evaluation cases and check expected text",
    )
    parser.add_argument("--top-k", "-k", type=int, default=5)
    parser.add_argument("--evaluate", type=Path, help="JSON evaluation cases")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("results"),
        help="Directory for the accumulated JSON and CSV result files",
    )
    parser.add_argument(
        "--vision-model",
        help="Optional Hugging Face image-to-text model",
    )
    args = parser.parse_args()

    if args.retrieval_mode == "embeddings" and not args.embedding_model:
        parser.error(
            "Embedding mode requires --embedding-model or AURA_EMBEDDING_MODEL."
        )
    if args.compare_retrieval and not args.evaluate:
        parser.error("--compare-retrieval requires --evaluate.")
    if args.compare_retrieval and not args.embedding_model:
        parser.error(
            "--compare-retrieval requires --embedding-model or "
            "AURA_EMBEDDING_MODEL."
        )
    if args.evaluate_answers and not args.evaluate:
        parser.error("--evaluate-answers requires --evaluate.")

    try:
        input_path = resolve_input_path(args.input, args.select_image)
    except ValueError as exc:
        parser.error(str(exc))
    if input_path is None:
        if args.select_image:
            parser.exit(0, "Image selection cancelled.\n")
        parser.error("Provide an input path or use --select-image.")

    paths = discover_inputs(input_path)
    load_errors: list[dict] = []
    chunks = load_corpus(
        paths,
        vision_model=args.vision_model,
        source_root=input_path if input_path.is_dir() else None,
        load_errors=load_errors,
    )
    needs_gateway = (
        args.ask
        or args.retrieval_mode == "embeddings"
        or args.compare_retrieval
        or args.describe_images
        or args.evaluate_answers
    )
    gateway_client = create_gateway_client() if needs_gateway else None
    if args.describe_images:
        add_gateway_image_descriptions(chunks, gateway_client, args.model)

    index = RAGIndex(
        embedding_client=(
            gateway_client if args.retrieval_mode == "embeddings" else None
        ),
        embedding_model=(
            args.embedding_model if args.retrieval_mode == "embeddings" else None
        ),
    )
    index.add(chunks)
    index.build()
    tfidf_index = None
    embedding_index = None
    if args.compare_retrieval:
        if args.retrieval_mode == "tfidf":
            tfidf_index = index
            embedding_index = RAGIndex(
                embedding_client=gateway_client,
                embedding_model=args.embedding_model,
            )
            embedding_index.add(chunks)
            embedding_index.build()
        else:
            embedding_index = index
            tfidf_index = RAGIndex()
            tfidf_index.add(chunks)
            tfidf_index.build()

    print(
        json.dumps(
            {
                "indexed_chunks": len(chunks),
                "modalities": sorted(
                    {chunk.modality for chunk in chunks}
                ),
                "files": len(paths),
                "load_errors": len(load_errors),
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
            image_input = (
                input_path
                if input_path.is_file()
                and input_path.suffix.lower()
                in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
                else None
            )
            matches = include_selected_image(matches, chunks, image_input)
            answer = generate_answer(
                gateway_client,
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
        answer_generator = None
        if args.evaluate_answers:
            answer_generator = lambda eval_query, eval_matches: generate_answer(
                gateway_client,
                args.model,
                eval_query,
                eval_matches,
            )
        evaluation_report = evaluate(
            index,
            args.evaluate,
            answer_generator=answer_generator,
        )
        if args.compare_retrieval:
            selected_evaluation = evaluation_report
            tfidf_evaluation = (
                selected_evaluation
                if args.retrieval_mode == "tfidf"
                else evaluate(tfidf_index, args.evaluate)
            )
            embedding_evaluation = (
                selected_evaluation
                if args.retrieval_mode == "embeddings"
                else evaluate(embedding_index, args.evaluate)
            )
            evaluation_report = {
                **selected_evaluation,
                "retrieval_comparison": {
                    "tfidf": tfidf_evaluation,
                    "embeddings": embedding_evaluation,
                },
            }
        print(json.dumps(evaluation_report, ensure_ascii=False, indent=2))

    if args.query or args.ask or args.evaluate:
        report = {
            "input_files": [path.name for path in paths],
            "indexed_chunks": len(chunks),
            "modalities": sorted({chunk.modality for chunk in chunks}),
            "query": query,
            "answer": answer,
            "retrieval_mode": args.retrieval_mode,
            "embedding_model": (
                args.embedding_model
                if args.retrieval_mode == "embeddings"
                else None
            ),
            "load_errors": load_errors,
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
