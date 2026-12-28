"""Unit and HTTP contract tests for the Elliot ProxyRecommender service."""

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from evaluator import (  # noqa: E402
    EvaluationExecutionError,
    EvaluationTimeoutError,
    ValidationError,
    build_proxy_config,
    evaluate_proxy,
    parse_and_validate_request,
    parse_performance_tsvs,
)
from server import ElliotRequestHandler, create_server  # noqa: E402


class EvaluatorValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.shared_root = Path(self._tmp.name) / "shared"
        self.shared_root.mkdir(parents=True)
        self.train = self.shared_root / "train.tsv"
        self.test = self.shared_root / "test.tsv"
        self.recs = self.shared_root / "recs.tsv"
        self.train.write_text("1\t10\t5\t100\n", encoding="utf-8")
        self.test.write_text("1\t20\t4\t200\n", encoding="utf-8")
        self.recs.write_text("1\t20\t0.95\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _valid_payload(self, **overrides: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "dataset_name": "movielens_1m",
            "train_path": str(self.train),
            "test_path": str(self.test),
            "recs_path": str(self.recs),
            "metrics": ["ndcg", "Recall"],
            "cutoffs": [10, 5],
        }
        payload.update(overrides)
        return payload

    def test_valid_request_normalizes_defaults_and_metrics(self) -> None:
        req = parse_and_validate_request(
            self._valid_payload(), allowed_roots=[self.shared_root]
        )
        self.assertEqual(req.dataset_name, "movielens_1m")
        self.assertEqual([m.elliot_name for m in req.metrics], ["nDCG", "Recall"])
        self.assertEqual(req.cutoffs, (5, 10))
        self.assertEqual(req.top_k, 10)
        self.assertEqual(req.relevance_threshold, 0)
        self.assertEqual(req.split, "test")
        self.assertFalse(req.save_recs)

    def test_rejects_path_outside_allowed_root(self) -> None:
        outside = Path(self._tmp.name) / "outside.tsv"
        outside.write_text("1\t10\t5\t100\n", encoding="utf-8")
        with self.assertRaises(ValidationError):
            parse_and_validate_request(
                self._valid_payload(train_path=str(outside)),
                allowed_roots=[self.shared_root],
            )

    def test_rejects_path_traversal(self) -> None:
        outside = Path(self._tmp.name) / "outside.tsv"
        outside.write_text("1\t10\t5\t100\n", encoding="utf-8")
        traversal = str(self.shared_root / ".." / "outside.tsv")
        with self.assertRaises(ValidationError):
            parse_and_validate_request(
                self._valid_payload(recs_path=traversal),
                allowed_roots=[self.shared_root],
            )

    def test_rejects_empty_file(self) -> None:
        empty = self.shared_root / "empty.tsv"
        empty.write_text("", encoding="utf-8")
        with self.assertRaises(ValidationError):
            parse_and_validate_request(
                self._valid_payload(recs_path=str(empty)),
                allowed_roots=[self.shared_root],
            )

    def test_rejects_unknown_and_complex_metrics(self) -> None:
        for bad_metric in ("NotAMetric", "UserMADrating", "BiasDisparityBD"):
            with self.assertRaises(ValidationError):
                parse_and_validate_request(
                    self._valid_payload(metrics=[bad_metric]),
                    allowed_roots=[self.shared_root],
                )

    def test_rejects_top_k_smaller_than_max_cutoff(self) -> None:
        with self.assertRaises(ValidationError):
            parse_and_validate_request(
                self._valid_payload(cutoffs=[5, 20], top_k=10),
                allowed_roots=[self.shared_root],
            )

    def test_rejects_bool_in_numeric_fields(self) -> None:
        for bad in (
            {"cutoffs": [True]},
            {"top_k": True},
            {"relevance_threshold": False},
            {"timeout_seconds": True},
        ):
            with self.assertRaises(ValidationError):
                parse_and_validate_request(
                    self._valid_payload(**bad),
                    allowed_roots=[self.shared_root],
                )

    def test_build_proxy_config_structure(self) -> None:
        req = parse_and_validate_request(
            self._valid_payload(relevance_threshold=3.5),
            allowed_roots=[self.shared_root],
        )
        workdir = Path(self._tmp.name) / "work"
        config = build_proxy_config(req, workdir)
        exp = config["experiment"]
        self.assertEqual(exp["version"], "0.3.1")
        self.assertEqual(exp["data_config"]["strategy"], "fixed")
        self.assertEqual(exp["top_k"], 10)
        self.assertEqual(exp["evaluation"]["simple_metrics"], ["nDCG", "Recall"])
        self.assertEqual(exp["evaluation"]["cutoffs"], [5, 10])
        self.assertEqual(exp["evaluation"]["relevance_threshold"], 3.5)
        self.assertEqual(exp["models"]["ProxyRecommender"]["path"], str(self.recs.resolve()))
        self.assertFalse(exp["models"]["ProxyRecommender"]["meta"]["save_recs"])


class PerformanceParsingTests(unittest.TestCase):
    def test_parses_multi_cutoff_and_full_precision_golden_value(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            perf_dir = Path(tmp)
            (perf_dir / "rec_cutoff_5_relthreshold_0_2026_12_28_10_00_00.tsv").write_text(
                "model\tnDCG\tRMSE\nItemKNN\t0.3123456789012345\t0.9123\n",
                encoding="utf-8",
            )
            (perf_dir / "rec_cutoff_10_relthreshold_0_2026_12_28_10_00_01.tsv").write_text(
                "model\tnDCG\tRMSE\nItemKNN\t0.2956515555727667\t0.9123\n",
                encoding="utf-8",
            )

            req = parse_and_validate_request(
                {
                    "dataset_name": "movielens_1m",
                    "train_path": str(perf_dir / "rec_cutoff_5_relthreshold_0_2026_12_28_10_00_00.tsv"),
                    "test_path": str(perf_dir / "rec_cutoff_5_relthreshold_0_2026_12_28_10_00_00.tsv"),
                    "recs_path": str(perf_dir / "rec_cutoff_5_relthreshold_0_2026_12_28_10_00_00.tsv"),
                    "metrics": ["nDCG", "RMSE"],
                    "cutoffs": [5, 10],
                },
                allowed_roots=[perf_dir],
            )
            parsed = parse_performance_tsvs(perf_dir, "test", req.metrics)

            # RMSE is cutoff-independent, so it must be emitted once with k=None.
            self.assertEqual(len(parsed), 3)
            self.assertEqual(parsed[0]["metric"], "ndcg@5")
            self.assertEqual(parsed[0]["k"], 5)
            self.assertEqual(parsed[0]["direction"], "max")
            self.assertEqual(parsed[0]["value"], 0.3123456789012345)

            self.assertEqual(parsed[1]["metric"], "rmse")
            self.assertIsNone(parsed[1]["k"])
            self.assertEqual(parsed[1]["direction"], "min")
            self.assertEqual(parsed[1]["value"], 0.9123)

            self.assertEqual(parsed[2]["metric"], "ndcg@10")
            self.assertEqual(parsed[2]["k"], 10)
            self.assertEqual(parsed[2]["value"], 0.2956515555727667)

    def test_evaluate_proxy_uses_isolated_tempdir_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared = Path(tmp) / "shared"
            shared.mkdir()
            for name in ("train.tsv", "test.tsv", "recs.tsv"):
                (shared / name).write_text("1\t2\t5\n", encoding="utf-8")

            captured_config_path: Dict[str, Path] = {}

            def fake_runner(
                config_path: Path, timeout_seconds: float, log_dir: Path
            ) -> Tuple[str, str]:
                captured_config_path["path"] = config_path
                cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                perf_dir = Path(cfg["experiment"]["path_output_rec_performance"])
                perf_dir.mkdir(parents=True, exist_ok=True)
                (perf_dir / "rec_cutoff_10_relthreshold_0_2026_12_28_10_00_00.tsv").write_text(
                    "model\tnDCG\nrecs\t0.2956515555727667\n",
                    encoding="utf-8",
                )
                (log_dir / "elliot.log").write_text(
                    "Start experiment\nEnd experiment\n", encoding="utf-8"
                )
                return "", ""

            result = evaluate_proxy(
                {
                    "dataset_name": "movielens_1m",
                    "train_path": str(shared / "train.tsv"),
                    "test_path": str(shared / "test.tsv"),
                    "recs_path": str(shared / "recs.tsv"),
                    "metrics": ["nDCG"],
                    "cutoffs": [10],
                },
                allowed_roots=[shared],
                runner=fake_runner,
            )

            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["metrics"][0]["metric"], "ndcg@10")
            self.assertEqual(result["metrics"][0]["value"], 0.2956515555727667)
            self.assertIn("End experiment", result["log_tail"])
            self.assertFalse(captured_config_path["path"].exists())


class HttpServerContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_server(host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self._orig_eval = ElliotRequestHandler.evaluate_fn

    def tearDown(self) -> None:
        ElliotRequestHandler.evaluate_fn = self._orig_eval
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(
        self, method: str, path: str, body: Any = None
    ) -> Tuple[int, Dict[str, Any]]:
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body).encode("utf-8") if not isinstance(body, bytes) else body
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_health_and_supported_metrics(self) -> None:
        status, body = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["elliot_version"], "0.3.1")

        status, body = self._request("GET", "/metrics/supported")
        self.assertEqual(status, 200)
        names = [m["elliot_name"] for m in body["metrics"]]
        self.assertIn("nDCG", names)
        self.assertIn("RMSE", names)

    def test_error_status_mapping(self) -> None:
        status, _ = self._request("GET", "/does-not-exist")
        self.assertEqual(status, 404)

        status, _ = self._request("POST", "/evaluate/proxy", body=b"{not-json")
        self.assertEqual(status, 400)

        ElliotRequestHandler.evaluate_fn = staticmethod(
            lambda _p: (_ for _ in ()).throw(ValidationError("bad input"))
        )
        status, body = self._request("POST", "/evaluate/proxy", body={})
        self.assertEqual(status, 422)
        self.assertEqual(body["detail"], "bad input")

        ElliotRequestHandler.evaluate_fn = staticmethod(
            lambda _p: (_ for _ in ()).throw(EvaluationTimeoutError("timed out"))
        )
        status, _ = self._request("POST", "/evaluate/proxy", body={})
        self.assertEqual(status, 504)

        ElliotRequestHandler.evaluate_fn = staticmethod(
            lambda _p: (_ for _ in ()).throw(
                EvaluationExecutionError("boom", exit_code=1, stderr_tail="err", log_tail="log")
            )
        )
        status, body = self._request("POST", "/evaluate/proxy", body={})
        self.assertEqual(status, 500)
        self.assertEqual(body["exit_code"], 1)


if __name__ == "__main__":
    unittest.main()
