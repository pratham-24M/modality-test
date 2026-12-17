import csv
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from PIL import Image

from aura_rag import (
    Chunk,
    ModalityLoader,
    RAGIndex,
    add_gateway_image_descriptions,
    create_gateway_client,
    evaluate,
    generate_answer,
    include_selected_image,
    load_corpus,
    resolve_input_path,
    save_result_files,
)


class MultimodalRAGTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_csv_rows_and_schema_are_indexed(self):
        path = self.root / "sales.csv"
        pd.DataFrame(
            {"product": ["Laptop", "Phone"], "price": [1200, 800]}
        ).to_csv(path, index=False)

        chunks = ModalityLoader().load(path)

        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(chunk.modality == "table" for chunk in chunks))
        self.assertIn("Laptop", chunks[1].text)
        self.assertIn("product", chunks[0].text)

    def test_image_load_returns_image_metadata_and_text(self):
        path = self.root / "invoice_2027.png"
        Image.new("RGB", (320, 200), "white").save(path)

        chunks = ModalityLoader().load(path)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].modality, "image")
        self.assertEqual(chunks[0].metadata["width"], 320)
        self.assertEqual(chunks[0].metadata["height"], 200)

    def test_manual_image_selection_resolves_selected_path(self):
        selected_path = self.root / "selected.png"
        with patch("aura_rag.select_image_file", return_value=selected_path):
            self.assertEqual(
                resolve_input_path(None, use_image_picker=True),
                selected_path,
            )

    def test_same_filename_in_different_folders_gets_unique_chunk_ids(self):
        first_dir = self.root / "first"
        second_dir = self.root / "second"
        first_dir.mkdir()
        second_dir.mkdir()
        for folder, product in ((first_dir, "Red Marker"), (second_dir, "Blue Pen")):
            pd.DataFrame({"item": [product]}).to_csv(
                folder / "inventory.csv", index=False
            )

        paths = sorted(self.root.rglob("inventory.csv"))
        chunks = load_corpus(paths, source_root=self.root)
        row_ids = [chunk.chunk_id for chunk in chunks if ":row-" in chunk.chunk_id]

        self.assertEqual(len(row_ids), 2)
        self.assertEqual(len(set(row_ids)), 2)
        self.assertTrue(any(chunk_id.startswith("first/") for chunk_id in row_ids))
        self.assertTrue(any(chunk_id.startswith("second/") for chunk_id in row_ids))

    def test_load_corpus_reports_unreadable_files(self):
        path = self.root / "broken.png"
        path.write_text("not an image", encoding="utf-8")
        errors = []

        chunks = load_corpus([path], load_errors=errors)

        self.assertEqual(chunks, [])
        self.assertEqual(errors[0]["source"], "broken.png")
        self.assertIn("error", errors[0])

    def test_retrieval_and_evaluation_can_find_a_table_row(self):
        csv_path = self.root / "inventory.csv"
        pd.DataFrame(
            {"item": ["Blue Pen", "Red Marker"], "stock": [12, 4]}
        ).to_csv(csv_path, index=False)

        chunks = ModalityLoader().load(csv_path)
        index = RAGIndex()
        index.add(chunks)
        index.build()
        matches = index.search("How many Red Marker are in stock?")

        self.assertTrue(matches)
        self.assertIn("Red Marker", matches[0][0].text)

        evaluation_path = self.root / "evaluation.json"
        evaluation_path.write_text(json.dumps({
            "top_k": 3,
            "cases": [{
                "query": "How many Red Marker are in stock?",
                "expected_source_ids": [chunks[2].chunk_id],
                "expected_modalities": ["table"],
                "expected_answer_contains": ["4", "red markers"],
            }],
        }), encoding="utf-8")
        report = evaluate(
            index,
            evaluation_path,
            answer_generator=lambda query, retrieved: (
                f"There are 4 red markers. Query: {query}; sources: {len(retrieved)}"
            ),
        )
        self.assertEqual(report["hit_at_1"], 1.0)
        self.assertEqual(report["recall_at_k"], 1.0)
        self.assertEqual(report["mrr"], 1.0)
        self.assertEqual(report["modality_hit_at_k"]["table"], 1.0)
        self.assertEqual(report["answer_accuracy"], 1.0)

    def test_gateway_answer_uses_retrieved_context_and_selected_model(self):
        class FakeCompletions:
            def create(self, **kwargs):
                self.request = kwargs

                class Message:
                    content = "There are 4 markers. [inventory.csv:row-1]"

                class Choice:
                    message = Message()

                class Completion:
                    choices = [Choice()]

                return Completion()

        class FakeClient:
            def __init__(self):
                self.chat = type("Chat", (), {})()
                self.chat.completions = FakeCompletions()

        client = FakeClient()
        chunk = Chunk(
            chunk_id="inventory.csv:row-1",
            modality="table",
            source="inventory.csv",
            text="item: Red Marker; stock: 4",
            metadata={},
        )

        answer = generate_answer(
            client,
            "gwdg.qwen3.5-397b-a17b",
            "How many Red Markers are in stock?",
            [(chunk, 0.9)],
        )

        self.assertIn("4 markers", answer)
        self.assertEqual(
            client.chat.completions.request["model"],
            "gwdg.qwen3.5-397b-a17b",
        )
        self.assertIn(
            "item: Red Marker; stock: 4",
            client.chat.completions.request["messages"][1]["content"],
        )

    def test_gateway_answer_includes_retrieved_image_as_image_input(self):
        class FakeCompletions:
            def create(self, **kwargs):
                self.request = kwargs

                class Message:
                    content = "A landscape photograph."

                class Choice:
                    message = Message()

                class Completion:
                    choices = [Choice()]

                return Completion()

        class FakeClient:
            def __init__(self):
                self.chat = type("Chat", (), {})()
                self.chat.completions = FakeCompletions()

        image_path = self.root / "landscape.png"
        Image.new("RGB", (16, 12), "blue").save(image_path)
        chunk = Chunk(
            chunk_id="landscape.png:image",
            modality="image",
            source=str(image_path),
            text="Image file landscape.png.",
            metadata={},
        )
        client = FakeClient()

        answer = generate_answer(
            client,
            "gwdg.qwen3.5-397b-a17b",
            "Describe the image.",
            [(chunk, 0.9)],
        )

        self.assertEqual(answer, "A landscape photograph.")
        content = client.chat.completions.request["messages"][1]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(
            content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        )

    def test_selected_image_is_included_even_if_not_retrieved(self):
        image_path = self.root / "selected.png"
        Image.new("RGB", (16, 12), "blue").save(image_path)
        image_chunk = ModalityLoader().load(image_path)[0]
        text_chunk = Chunk(
            chunk_id="notes.txt:row-0",
            modality="text",
            source="notes.txt",
            text="Unrelated text",
            metadata={},
        )

        matches = include_selected_image(
            [(text_chunk, 0.8)],
            [text_chunk, image_chunk],
            image_path,
        )

        self.assertEqual(len(matches), 2)
        self.assertEqual(matches[-1], (image_chunk, 0.0))

    def test_gateway_caption_is_added_to_image_text_for_retrieval(self):
        class FakeCompletions:
            def create(self, **kwargs):
                self.request = kwargs

                class Message:
                    content = "A blue landscape with a river."

                class Choice:
                    message = Message()

                class Completion:
                    choices = [Choice()]

                return Completion()

        class FakeClient:
            def __init__(self):
                self.chat = SimpleNamespace(
                    completions=FakeCompletions()
                )

        image_path = self.root / "scene.png"
        Image.new("RGB", (16, 12), "blue").save(image_path)
        chunk = ModalityLoader().load(image_path)[0]
        client = FakeClient()

        add_gateway_image_descriptions([chunk], client, "vision-model")

        self.assertIn("blue landscape with a river", chunk.text)
        self.assertEqual(
            chunk.metadata["gateway_vision_description"],
            "A blue landscape with a river.",
        )

    def test_evaluation_tracks_image_retrieval_and_answer_check(self):
        image_path = self.root / "landscape.png"
        Image.new("RGB", (16, 12), "blue").save(image_path)
        image_chunk = ModalityLoader().load(image_path)[0]
        image_chunk.text += " Vision description: a blue landscape with a river."
        index = RAGIndex()
        index.add([image_chunk])
        index.build()
        evaluation_path = self.root / "image-evaluation.json"
        evaluation_path.write_text(json.dumps({
            "top_k": 1,
            "cases": [{
                "query": "Find a blue river landscape",
                "expected_source_ids": [image_chunk.chunk_id],
                "expected_modalities": ["image"],
                "expected_answer_contains": ["blue landscape"],
            }],
        }), encoding="utf-8")

        report = evaluate(
            index,
            evaluation_path,
            answer_generator=lambda query, retrieved: (
                f"A blue landscape. Query: {query}; sources: {len(retrieved)}"
            ),
        )

        self.assertEqual(report["hit_at_k"], 1.0)
        self.assertEqual(report["modality_hit_at_k"]["image"], 1.0)
        self.assertEqual(report["answer_accuracy"], 1.0)

    def test_embedding_index_retrieves_with_gateway_vectors(self):
        class FakeEmbeddings:
            def create(self, model, input):
                self.last_model = model
                vectors = []
                for text in input:
                    if "Red Marker" in text or "red marker" in text:
                        vector = [1.0, 0.0]
                    else:
                        vector = [0.0, 1.0]
                    vectors.append(
                        SimpleNamespace(embedding=vector, index=len(vectors))
                    )
                return SimpleNamespace(data=vectors)

        fake_embeddings = FakeEmbeddings()
        client = SimpleNamespace(embeddings=fake_embeddings)
        index = RAGIndex(client, "test-embedding-model")
        red_chunk = Chunk(
            chunk_id="red:row-0",
            modality="table",
            source="red.csv",
            text="Red Marker stock 4",
            metadata={},
        )
        blue_chunk = Chunk(
            chunk_id="blue:row-0",
            modality="table",
            source="blue.csv",
            text="Blue Pen stock 12",
            metadata={},
        )
        index.add([red_chunk, blue_chunk])
        index.build()
        matches = index.search("How many red markers?")

        self.assertEqual(matches[0][0], red_chunk)
        self.assertEqual(fake_embeddings.last_model, "test-embedding-model")

    def test_gateway_client_loads_api_key_from_env_file(self):
        env_path = self.root / ".env"
        env_path.write_text("API_KEY=test-gateway-key\n", encoding="utf-8")
        with patch.dict(os.environ, {}, clear=True):
            client = create_gateway_client(dotenv_path=env_path)
        self.assertEqual(client.api_key, "test-gateway-key")

    def test_result_report_is_saved_as_json_and_csv(self):
        source_path = self.root / "private-folder" / "inventory.csv"
        chunk = Chunk(
            chunk_id="inventory.csv:inventory.csv:row-0",
            modality="table",
            source=str(source_path),
            text="item: Red Marker; stock: 4",
            metadata={"row": 0},
        )
        report = {
            "query": "How many Red Markers are in stock?",
            "answer": "There are 4.",
            "retrieved": [{
                "chunk_id": chunk.chunk_id,
                "modality": chunk.modality,
                "source": Path(chunk.source).name,
                "score": 0.9,
                "text": chunk.text,
                "metadata": chunk.metadata,
            }],
        }

        output_dir = self.root / "results"
        json_path, csv_path = save_result_files(report, output_dir)
        second_report = {
            **report,
            "query": "How many Blue Pens are in stock?",
            "answer": "There are 12.",
        }
        second_json_path, second_csv_path = save_result_files(
            second_report, output_dir
        )

        self.assertTrue(json_path.is_file())
        self.assertTrue(csv_path.is_file())
        self.assertEqual(second_json_path, json_path)
        self.assertEqual(second_csv_path, csv_path)
        saved_reports = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(len(saved_reports), 2)
        self.assertEqual(saved_reports[0]["schema_version"], 1)
        self.assertTrue(saved_reports[0]["run_id"])
        self.assertEqual(saved_reports[0]["answer"], "There are 4.")
        self.assertEqual(
            saved_reports[1]["answer"], "There are 12."
        )
        self.assertIn("generated_at", saved_reports[0])
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        row = rows[0]
        self.assertEqual(row["query"], report["query"])
        self.assertEqual(row["answer"], report["answer"])
        self.assertEqual(row["source"], "inventory.csv")
        self.assertEqual(row["text"], chunk.text)
        self.assertEqual(rows[1]["query"], second_report["query"])
        self.assertEqual(
            sorted(path.name for path in output_dir.iterdir()),
            ["rag-results.csv", "rag-results.json"],
        )

    def test_result_writer_serializes_concurrent_runs(self):
        output_dir = self.root / "shared-results"

        def save_run(number):
            return save_result_files(
                {"query": f"query {number}", "retrieved": []},
                output_dir,
            )

        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(save_run, range(4)))

        self.assertEqual(len(set(results)), 1)
        json_path, csv_path = results[0]
        self.assertEqual(len(json.loads(json_path.read_text(encoding="utf-8"))), 4)
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 4)

    def test_result_writer_adds_columns_to_legacy_csv(self):
        output_dir = self.root / "legacy-results"
        output_dir.mkdir()
        csv_path = output_dir / "rag-results.csv"
        csv_path.write_text(
            "generated_at,query,answer\nold-time,old-query,old-answer\n",
            encoding="utf-8",
        )

        json_path, csv_path = save_result_files(
            {"query": "new-query", "retrieved": []},
            output_dir,
        )

        self.assertTrue(json_path.exists())
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["query"], "old-query")
        self.assertEqual(rows[0]["answer"], "old-answer")
        self.assertEqual(rows[1]["query"], "new-query")
        self.assertTrue(rows[0]["run_id"] == "")

    def test_result_writer_refuses_malformed_json_without_replacing_it(self):
        output_dir = self.root / "broken-results"
        output_dir.mkdir()
        json_path = output_dir / "rag-results.json"
        json_path.write_text("{broken", encoding="utf-8")

        with self.assertRaises(json.JSONDecodeError):
            save_result_files({"query": "test"}, output_dir)

        self.assertEqual(json_path.read_text(encoding="utf-8"), "{broken")

    def test_result_writer_records_each_comparison_backend_once(self):
        output_dir = self.root / "comparison-results"
        case = {
            "query": "Find the marker",
            "hit_at_1": True,
            "hit_at_k": True,
            "reciprocal_rank": 1.0,
            "retrieved": [{"chunk_id": "inventory.csv:row-0", "score": 0.9}],
        }
        save_result_files(
            {
                "retrieval_mode": "tfidf",
                "evaluation": {
                    "results": [case],
                    "retrieval_comparison": {
                        "tfidf": {"results": [case]},
                        "embeddings": {"results": [case]},
                    },
                },
                "retrieved": [],
            },
            output_dir,
        )

        with (output_dir / "rag-results.csv").open(
            encoding="utf-8-sig", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(
            [row["retrieval_backend"] for row in rows],
            ["tfidf", "embeddings"],
        )


if __name__ == "__main__":
    unittest.main()
