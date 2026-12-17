"""Integration checks run against a fresh local training run."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
import numpy as np

from api import app
from dataset import DIGESTS, dataset
from router import margin, normalized, select_threshold


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(Path("report.json").read_text())
        cls.client = cls.enterClassContext(TestClient(app))

    def test_ready(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ready")

    def test_malformed_input(self):
        for text in [" ", "a" * 1001, None]:
            response = self.client.post("/route", json={"text": text})
            self.assertEqual(response.status_code, 422)

    def test_integrity(self):
        with TemporaryDirectory(dir=".") as tmp:
            (Path(tmp) / next(iter(DIGESTS))).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                dataset(Path(tmp))

    def test_threshold_ties(self):
        self.assertIsNone(select_threshold(np.array([1, 1]), np.array([True, False])))
        self.assertEqual(select_threshold(np.array([2, 1]), np.array([True, False])), 2)

    def test_gap_and_group(self):
        self.assertAlmostEqual(margin(np.array([[1, 3, 8]]))[0], 5)
        self.assertEqual(normalized(" HELLO  there "), normalized("hello there"))

    def test_fallback(self):
        result = self.client.post("/route", json={"text": "!!!"}).json()
        self.assertEqual(result["action"], "review")

    def test_route(self):
        response = self.client.post("/route", json={"text": "Where is my new card? It has not arrived yet."})
        self.assertEqual(response.json()["candidates"][0], "card_arrival")
        self.assertEqual(response.json()["action"], "route")

    def test_quality(self):
        self.assertEqual(self.report["test"], 3080)
        self.assertEqual(self.report["intents"], 77)
        self.assertGreater(self.report["svm"]["macro_f1"], 0.88)
        self.assertGreater(self.report["coverage"], 0.80)
        self.assertGreater(self.report["routed_accuracy"], 0.93)
