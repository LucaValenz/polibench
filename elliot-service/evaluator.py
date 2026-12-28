"""Core evaluation logic for the Elliot ProxyRecommender HTTP service.

Designed for Python 3.8.20 (Elliot commit fc27efed) using only the Python
standard library plus PyYAML, which is already pinned in Elliot's lockfile.
"""

import csv
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

ELLIOT_VERSION = "0.3.1"
DEFAULT_ALLOWED_DATA_DIR = "/shared"
DEFAULT_ELLIOT_WORKDIR = "/opt/elliot"
DEFAULT_TIMEOUT_SECONDS = 300
MAX_TIMEOUT_SECONDS = 3600
MAX_LOG_TAIL_LINES = 40

_SAFE_DATASET_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_PERF_TSV_RE = re.compile(r"^rec_cutoff_(\d+)_relthreshold_.*\.tsv$")


@dataclass(frozen=True)
class MetricSpec:
    """Metadata for a simple metric natively supported by Elliot."""

    elliot_name: str
    direction: str  # "max" (higher is better) or "min" (lower is better)
    category: str
    cutoff_dependent: bool = True

    @property
    def polibench_base(self) -> str:
        return self.elliot_name.lower()


# Verified against elliot/evaluation/metrics/__init__.py (commit fc27efed):
# only metrics that do NOT require extra `additional_data` files.
SUPPORTED_SIMPLE_METRICS: Tuple[MetricSpec, ...] = (
    # Accuracy / Ranking
    MetricSpec("nDCG", "max", "accuracy", True),
    MetricSpec("nDCGRendle2020", "max", "accuracy", True),
    MetricSpec("Precision", "max", "accuracy", True),
    MetricSpec("Recall", "max", "accuracy", True),
    MetricSpec("HR", "max", "accuracy", True),
    MetricSpec("MRR", "max", "accuracy", True),
    MetricSpec("MAP", "max", "accuracy", True),
    MetricSpec("MAR", "max", "accuracy", True),
    MetricSpec("F1", "max", "accuracy", True),
    MetricSpec("LAUC", "max", "accuracy", True),
    MetricSpec("GAUC", "max", "accuracy", True),
    MetricSpec("AUC", "max", "accuracy", True),
    # Rating Error (cutoff-independent in Elliot; lower is better)
    MetricSpec("MAE", "min", "rating", False),
    MetricSpec("MSE", "min", "rating", False),
    MetricSpec("RMSE", "min", "rating", False),
    # Coverage
    MetricSpec("ItemCoverage", "max", "coverage", True),
    MetricSpec("UserCoverage", "max", "coverage", True),
    MetricSpec("UserCoverageAtN", "max", "coverage", True),
    MetricSpec("NumRetrieved", "max", "coverage", True),
    # Diversity (Elliot GiniIndex returns 1 - gini, so higher = more diverse)
    MetricSpec("Gini", "max", "diversity", True),
    MetricSpec("SEntropy", "max", "diversity", True),
    # Novelty
    MetricSpec("EFD", "max", "novelty", True),
    MetricSpec("EPC", "max", "novelty", True),
    # Bias / Popularity
    MetricSpec("ARP", "min", "bias", True),
    MetricSpec("APLT", "max", "bias", True),
    MetricSpec("ACLT", "max", "bias", True),
    MetricSpec("PopRSP", "min", "bias", True),
    MetricSpec("PopREO", "min", "bias", True),
)

_METRIC_BY_LOWER: Dict[str, MetricSpec] = {
    spec.elliot_name.lower(): spec for spec in SUPPORTED_SIMPLE_METRICS
}


class ValidationError(ValueError):
    """Raised when an incoming evaluation request is invalid (HTTP 422)."""


class EvaluationTimeoutError(TimeoutError):
    """Raised when the Elliot subprocess exceeds its timeout (HTTP 504)."""


class EvaluationExecutionError(RuntimeError):
    """Raised when Elliot exits with an error or missing outputs (HTTP 500)."""

    def __init__(
        self,
        message: str,
        exit_code: Optional[int] = None,
        stderr_tail: str = "",
        log_tail: str = "",
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.stderr_tail = stderr_tail
        self.log_tail = log_tail


@dataclass(frozen=True)
class ProxyEvaluationRequest:
    """Validated parameters for a single ProxyRecommender evaluation."""

    dataset_name: str
    train_path: Path
    test_path: Path
    recs_path: Path
    metrics: Tuple[MetricSpec, ...]
    cutoffs: Tuple[int, ...]
    top_k: int
    relevance_threshold: float
    split: str
    timeout_seconds: float
    save_recs: bool


def list_supported_metrics() -> List[Dict[str, Any]]:
    """Return metadata for all simple metrics supported by the service."""
    return [
        {
            "elliot_name": spec.elliot_name,
            "polibench_base": spec.polibench_base,
            "direction": spec.direction,
            "category": spec.category,
            "cutoff_dependent": spec.cutoff_dependent,
        }
        for spec in SUPPORTED_SIMPLE_METRICS
    ]


def get_allowed_roots(env_value: Optional[str] = None) -> Tuple[Path, ...]:
    """Parse allowed root directories from env (colon/os.pathsep separated)."""
    raw = env_value if env_value is not None else os.environ.get(
        "ELLIOT_ALLOWED_DATA_DIR", DEFAULT_ALLOWED_DATA_DIR
    )
    parts = [item.strip() for item in raw.split(os.pathsep) if item.strip()]
    if not parts:
        parts = [DEFAULT_ALLOWED_DATA_DIR]
    return tuple(Path(item).resolve() for item in parts)


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_within_allowed_roots(path: Path, allowed_roots: Sequence[Path]) -> bool:
    resolved = path.resolve()
    for root in allowed_roots:
        resolved_root = root.resolve()
        try:
            common = os.path.commonpath([str(resolved), str(resolved_root)])
        except ValueError:
            # Different drives on Windows.
            continue
        if common == str(resolved_root):
            return True
    return False


def _validate_input_file(
    raw_path: Any,
    field_name: str,
    allowed_roots: Sequence[Path],
) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValidationError(f"'{field_name}' deve essere un percorso file non vuoto")

    candidate = Path(raw_path.strip()).resolve()
    if not _is_within_allowed_roots(candidate, allowed_roots):
        roots_str = ", ".join(str(r) for r in allowed_roots)
        raise ValidationError(
            f"'{field_name}' non consentito: il percorso deve trovarsi in [{roots_str}]"
        )
    if not candidate.is_file():
        raise ValidationError(f"'{field_name}' non trovato: {candidate}")
    if candidate.stat().st_size == 0:
        raise ValidationError(f"'{field_name}' è vuoto: {candidate}")
    return candidate


def _validate_dataset_name(raw_name: Any) -> str:
    if raw_name is None:
        return "dataset"
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValidationError("'dataset_name' deve essere una stringa non vuota")
    cleaned = raw_name.strip()
    if not _SAFE_DATASET_RE.match(cleaned):
        raise ValidationError(
            "'dataset_name' può contenere solo lettere, numeri, '.', '_' e '-'"
        )
    return cleaned


def _validate_metrics(raw_metrics: Any) -> Tuple[MetricSpec, ...]:
    if not isinstance(raw_metrics, list) or not raw_metrics:
        raise ValidationError("'metrics' deve essere una lista non vuota di stringhe")

    resolved: List[MetricSpec] = []
    seen = set()
    invalid: List[str] = []

    for item in raw_metrics:
        if not isinstance(item, str) or not item.strip():
            invalid.append(repr(item))
            continue
        key = item.strip().lower()
        spec = _METRIC_BY_LOWER.get(key)
        if spec is None:
            invalid.append(item.strip())
            continue
        if spec.elliot_name not in seen:
            seen.add(spec.elliot_name)
            resolved.append(spec)

    if invalid:
        raise ValidationError(
            f"Metriche Elliot non supportate in simple_metrics: {', '.join(invalid)}"
        )
    return tuple(resolved)


def _validate_cutoffs(raw_cutoffs: Any) -> Tuple[int, ...]:
    if not isinstance(raw_cutoffs, list) or not raw_cutoffs:
        raise ValidationError("'cutoffs' deve essere una lista non vuota di interi positivi")

    cutoffs: List[int] = []
    seen = set()
    for item in raw_cutoffs:
        if _is_bool(item) or not isinstance(item, int) or item <= 0:
            raise ValidationError(
                f"Valore cutoff non valido: {item!r} (atteso intero > 0)"
            )
        if item not in seen:
            seen.add(item)
            cutoffs.append(item)
    return tuple(sorted(cutoffs))


def _validate_top_k(raw_top_k: Any, cutoffs: Sequence[int]) -> int:
    max_cutoff = max(cutoffs)
    if raw_top_k is None:
        return max_cutoff
    if _is_bool(raw_top_k) or not isinstance(raw_top_k, int) or raw_top_k <= 0:
        raise ValidationError("'top_k' deve essere un intero positivo")
    if raw_top_k < max_cutoff:
        raise ValidationError(
            f"'top_k' ({raw_top_k}) deve essere maggiore o uguale al cutoff massimo ({max_cutoff})"
        )
    return raw_top_k


def _validate_relevance_threshold(raw_value: Any) -> float:
    if raw_value is None:
        return 0
    if _is_bool(raw_value) or not isinstance(raw_value, (int, float)):
        raise ValidationError("'relevance_threshold' deve essere un numero")
    if not math.isfinite(float(raw_value)):
        raise ValidationError("'relevance_threshold' deve essere un numero finito")
    # Preserve int when integer-valued so Elliot YAML matches native defaults (e.g. 0).
    if isinstance(raw_value, int) or float(raw_value).is_integer():
        return int(raw_value)
    return float(raw_value)


def _validate_split(raw_split: Any) -> str:
    if raw_split is None:
        return "test"
    if not isinstance(raw_split, str):
        raise ValidationError("'split' deve essere 'test' o 'validation'")
    normalized = raw_split.strip().lower()
    if normalized not in ("test", "validation"):
        raise ValidationError("'split' deve essere 'test' o 'validation'")
    return normalized


def _validate_timeout(raw_timeout: Any) -> float:
    if raw_timeout is None:
        return float(DEFAULT_TIMEOUT_SECONDS)
    if _is_bool(raw_timeout) or not isinstance(raw_timeout, (int, float)):
        raise ValidationError("'timeout_seconds' deve essere un numero positivo")
    val = float(raw_timeout)
    if not math.isfinite(val) or val <= 0 or val > MAX_TIMEOUT_SECONDS:
        raise ValidationError(
            f"'timeout_seconds' deve essere compreso tra 1 e {MAX_TIMEOUT_SECONDS}"
        )
    return val


def _validate_save_recs(raw_value: Any) -> bool:
    if raw_value is None:
        return False
    if not isinstance(raw_value, bool):
        raise ValidationError("'save_recs' deve essere un booleano")
    return raw_value


def parse_and_validate_request(
    payload: Any,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> ProxyEvaluationRequest:
    """Validate and normalize a JSON dict into a ProxyEvaluationRequest."""
    if not isinstance(payload, dict):
        raise ValidationError("Il body JSON deve essere un oggetto")

    roots = tuple(allowed_roots) if allowed_roots is not None else get_allowed_roots()
    dataset_name = _validate_dataset_name(payload.get("dataset_name"))
    train_path = _validate_input_file(payload.get("train_path"), "train_path", roots)
    test_path = _validate_input_file(payload.get("test_path"), "test_path", roots)
    recs_path = _validate_input_file(payload.get("recs_path"), "recs_path", roots)
    metrics = _validate_metrics(payload.get("metrics"))
    cutoffs = _validate_cutoffs(payload.get("cutoffs"))
    top_k = _validate_top_k(payload.get("top_k"), cutoffs)
    relevance_threshold = _validate_relevance_threshold(
        payload.get("relevance_threshold")
    )
    split = _validate_split(payload.get("split"))
    timeout_seconds = _validate_timeout(payload.get("timeout_seconds"))
    save_recs = _validate_save_recs(payload.get("save_recs"))

    return ProxyEvaluationRequest(
        dataset_name=dataset_name,
        train_path=train_path,
        test_path=test_path,
        recs_path=recs_path,
        metrics=metrics,
        cutoffs=cutoffs,
        top_k=top_k,
        relevance_threshold=relevance_threshold,
        split=split,
        timeout_seconds=timeout_seconds,
        save_recs=save_recs,
    )


def build_proxy_config(
    request: ProxyEvaluationRequest,
    workdir: Path,
) -> Dict[str, Any]:
    """Build a native Elliot YAML configuration dict for ProxyRecommender."""
    return {
        "experiment": {
            "version": ELLIOT_VERSION,
            "dataset": request.dataset_name,
            "data_config": {
                "strategy": "fixed",
                "train_path": str(request.train_path),
                "test_path": str(request.test_path),
            },
            "top_k": request.top_k,
            "evaluation": {
                "simple_metrics": [spec.elliot_name for spec in request.metrics],
                "cutoffs": list(request.cutoffs),
                "relevance_threshold": request.relevance_threshold,
            },
            "path_output_rec_result": str(workdir / "results" / "recs"),
            "path_output_rec_weight": str(workdir / "results" / "weights"),
            "path_output_rec_performance": str(workdir / "results" / "performance"),
            "path_log_folder": str(workdir / "log"),
            "models": {
                "ProxyRecommender": {
                    "meta": {
                        "save_recs": request.save_recs,
                    },
                    "path": str(request.recs_path),
                }
            },
        }
    }


def _tail_text(text: str, max_lines: int = MAX_LOG_TAIL_LINES) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return "\n".join(lines[-max_lines:])


def _read_elliot_log_tail(log_dir: Path, max_lines: int = MAX_LOG_TAIL_LINES) -> str:
    log_file = log_dir / "elliot.log"
    if not log_file.is_file():
        return ""
    try:
        content = log_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return _tail_text(content, max_lines=max_lines)


def run_elliot_subprocess(
    config_path: Path,
    timeout_seconds: float,
    log_dir: Path,
    python_executable: str = sys.executable,
    elliot_workdir: Optional[str] = None,
) -> Tuple[str, str]:
    """Execute elliot.run.run_experiment(config_path) in an isolated subprocess."""
    workdir = elliot_workdir or os.environ.get("ELLIOT_WORKDIR", DEFAULT_ELLIOT_WORKDIR)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{workdir}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else workdir
    )

    cmd = [
        python_executable,
        "-c",
        (
            "import sys; "
            "from elliot.run import run_experiment; "
            "run_experiment(sys.argv[1])"
        ),
        str(config_path),
    ]

    try:
        completed = subprocess.run(
            cmd,
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise EvaluationTimeoutError(
            f"Valutazione Elliot scaduta dopo {timeout_seconds} secondi"
        ) from exc

    if completed.returncode != 0:
        log_tail = _read_elliot_log_tail(log_dir)
        stderr_tail = _tail_text(completed.stderr or "")
        raise EvaluationExecutionError(
            f"Elliot terminato con codice di errore {completed.returncode}",
            exit_code=completed.returncode,
            stderr_tail=stderr_tail,
            log_tail=log_tail,
        )

    return completed.stdout or "", completed.stderr or ""


def parse_performance_tsvs(
    performance_dir: Path,
    split: str,
    requested_metrics: Sequence[MetricSpec],
) -> List[Dict[str, Any]]:
    """Parse Elliot's rec_cutoff_*.tsv output files into Polibench metric records."""
    if not performance_dir.is_dir():
        raise EvaluationExecutionError(
            f"Cartella performance di Elliot non trovata: {performance_dir}"
        )

    files_by_cutoff: Dict[int, Path] = {}
    for entry in sorted(performance_dir.iterdir()):
        if not entry.is_file():
            continue
        match = _PERF_TSV_RE.match(entry.name)
        if match:
            cutoff = int(match.group(1))
            # If multiple timestamped files exist for the same cutoff, keep latest by name.
            files_by_cutoff[cutoff] = entry

    if not files_by_cutoff:
        raise EvaluationExecutionError(
            "Nessun file TSV di metriche (rec_cutoff_*.tsv) prodotto da Elliot"
        )

    metric_order = {spec.elliot_name.lower(): idx for idx, spec in enumerate(requested_metrics)}
    results: List[Dict[str, Any]] = []
    emitted_cutoff_independent = set()

    for cutoff in sorted(files_by_cutoff.keys()):
        tsv_path = files_by_cutoff[cutoff]
        with tsv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            rows = list(reader)

        if not rows:
            raise EvaluationExecutionError(f"File TSV vuoto: {tsv_path.name}")
        row = rows[0]

        cutoff_entries: List[Tuple[int, str, Dict[str, Any]]] = []
        for col_name, raw_val in row.items():
            if col_name is None or col_name.strip() == "" or col_name.strip() == "model":
                continue
            key = col_name.strip().lower()
            spec = _METRIC_BY_LOWER.get(key)
            elliot_name = spec.elliot_name if spec is not None else col_name.strip()
            direction = spec.direction if spec is not None else "max"
            cutoff_dependent = spec.cutoff_dependent if spec is not None else True

            if not cutoff_dependent:
                if elliot_name in emitted_cutoff_independent:
                    continue
                emitted_cutoff_independent.add(elliot_name)

            try:
                numeric_value = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise EvaluationExecutionError(
                    f"Valore numerico non valido per {elliot_name} in {tsv_path.name}: {raw_val!r}"
                ) from exc

            if not math.isfinite(numeric_value):
                raise EvaluationExecutionError(
                    f"Valore non finito per {elliot_name} in {tsv_path.name}: {raw_val!r}"
                )

            if cutoff_dependent:
                metric_name = f"{elliot_name.lower()}@{cutoff}"
                metric_k: Optional[int] = cutoff
            else:
                metric_name = elliot_name.lower()
                metric_k = None

            order_idx = metric_order.get(key, len(metric_order))
            cutoff_entries.append(
                (
                    order_idx,
                    metric_name,
                    {
                        "metric": metric_name,
                        "elliot_metric": elliot_name,
                        "k": metric_k,
                        "value": numeric_value,
                        "split": split,
                        "direction": direction,
                    },
                )
            )

        cutoff_entries.sort(key=lambda item: (item[0], item[1]))
        results.extend(item[2] for item in cutoff_entries)

    if not results:
        raise EvaluationExecutionError(
            "Nessuna metrica estratta dai file TSV prodotti da Elliot"
        )

    return results


def evaluate_proxy(
    payload: Any,
    allowed_roots: Optional[Sequence[Path]] = None,
    runner=run_elliot_subprocess,
) -> Dict[str, Any]:
    """Validate input, run Elliot ProxyRecommender in isolation, and return JSON result."""
    request = parse_and_validate_request(payload, allowed_roots=allowed_roots)
    started = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="elliot_proxy_") as tmp_dir_str:
        workdir = Path(tmp_dir_str)
        log_dir = workdir / "log"
        performance_dir = workdir / "results" / "performance"
        log_dir.mkdir(parents=True, exist_ok=True)

        config = build_proxy_config(request, workdir)
        config_path = workdir / "config.yml"
        with config_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)

        runner(
            config_path=config_path,
            timeout_seconds=request.timeout_seconds,
            log_dir=log_dir,
        )

        metrics = parse_performance_tsvs(
            performance_dir=performance_dir,
            split=request.split,
            requested_metrics=request.metrics,
        )
        log_tail = _read_elliot_log_tail(log_dir)

    duration_seconds = round(time.monotonic() - started, 3)
    return {
        "status": "completed",
        "elliot_version": ELLIOT_VERSION,
        "duration_seconds": duration_seconds,
        "relevance_threshold": request.relevance_threshold,
        "metrics": metrics,
        "log_tail": log_tail,
    }
