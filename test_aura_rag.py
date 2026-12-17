import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from PIL import Image

from aura_rag import (
    Chunk,
    ModalityLoader,
    RAGIndex,
    create_gateway_client,
    evaluate,
    generate_answer,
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
            }],
        }), encoding="utf-8")
        report = evaluate(index, evaluation_path)
        self.assertEqual(report["hit_at_1"], 1.0)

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


if __name__ == "__main__":
    unittest.main()
