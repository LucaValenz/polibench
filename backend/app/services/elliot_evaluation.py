import asyncio
import contextlib
import json
import math
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import requests
from fastapi import HTTPException, UploadFile

from app.config.config import settings
from app.models.dataset_versions import DatasetVersion
from app.models.datasets import Dataset
from app.models.experiments import Artifacts, ElliotEvaluationInfo, Experiment, Status
from app.models.metrics import Direction, Metric, Split
from app.models.pipelines import Pipeline
from app.models.users import User
from app.schemas.experiments import (
    ElliotSupportedMetric,
    ExperimentCreate,
    ExperimentPublic,
)
from app.services.datasets import get_ml_model_by_uuid
from app.services.experiments import (
    _resolve_pipeline_dataset_and_version,
    _resolve_team_id,
)

_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(filename: str | None, fallback: str) -> str:
    if not filename:
        return fallback
    cleaned = "".join(ch for ch in filename if ch.isalnum() or ch in {"-", "_", "."})
    return cleaned or fallback


def _slugify_dataset_name(name: str) -> str:
    slug = _SAFE_SLUG_RE.sub("_", name.strip()).strip("_")
    return slug or "dataset"


def _parse_training_config(raw: str | None) -> dict[str, Any] | None:
    if raw is None or raw.strip() == "":
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"training_config JSON non valido: {exc}",
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=422,
            detail="training_config deve essere un oggetto JSON",
        )
    return parsed or None


def _parse_metrics_list(raw: str) -> list[str]:
    stripped = raw.strip()
    if not stripped:
        raise HTTPException(status_code=422, detail="Seleziona almeno una metrica")

    items: list[Any]
    if stripped.startswith("["):
        try:
            loaded = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Lista metriche JSON non valida: {exc}",
            ) from exc
        if not isinstance(loaded, list):
            raise HTTPException(
                status_code=422,
                detail="metrics deve essere una lista di nomi di metriche",
            )
        items = loaded
    else:
        items = [part.strip() for part in stripped.split(",")]

    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise HTTPException(
                status_code=422,
                detail="Ogni metrica deve essere una stringa non vuota",
            )
        clean = item.strip()
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            result.append(clean)

    if not result:
        raise HTTPException(status_code=422, detail="Seleziona almeno una metrica")
    return result


def _parse_cutoffs_list(raw: str) -> list[int]:
    stripped = raw.strip()
    if not stripped:
        raise HTTPException(
            status_code=422,
            detail="Specifica almeno un cutoff intero > 0",
        )

    items: list[Any]
    if stripped.startswith("["):
        try:
            loaded = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Lista cutoffs JSON non valida: {exc}",
            ) from exc
        if not isinstance(loaded, list):
            raise HTTPException(
                status_code=422,
                detail="cutoffs deve essere una lista di interi positivi",
            )
        items = loaded
    else:
        items = [part.strip() for part in stripped.split(",") if part.strip()]

    cutoffs: list[int] = []
    seen: set[int] = set()
    for item in items:
        if isinstance(item, bool):
            raise HTTPException(status_code=422, detail="Cutoff non valido: booleano")
        try:
            val = item if isinstance(item, int) else int(str(item).strip())
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Cutoff non valido '{item}': atteso intero positivo",
            ) from exc
        if val <= 0:
            raise HTTPException(
                status_code=422,
                detail=f"Cutoff non valido '{val}': deve essere > 0",
            )
        if val not in seen:
            seen.add(val)
            cutoffs.append(val)

    if not cutoffs:
        raise HTTPException(
            status_code=422,
            detail="Specifica almeno un cutoff intero > 0",
        )
    return sorted(cutoffs)


async def _stream_upload_to_path(upload: UploadFile, target: Path, label: str) -> str:
    if upload.filename is None or upload.filename.strip() == "":
        raise HTTPException(status_code=422, detail=f"Nome file mancante per {label}")

    total_bytes = 0
    with target.open("wb") as handle:
        while True:
            chunk = await upload.read(_CHUNK_SIZE)
            if not chunk:
                break
            handle.write(chunk)
            total_bytes += len(chunk)

    if total_bytes == 0:
        raise HTTPException(status_code=422, detail=f"Il file {label} è vuoto")

    with contextlib.suppress(OSError):
        os.chmod(target, 0o644)

    return _sanitize_filename(upload.filename, target.name)


def _fetch_supported_metrics_sync(base_url: str) -> list[dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/metrics/supported"
    resp = requests.get(url, timeout=5)
    resp.raise_for_status()
    body = resp.json()
    metrics = body.get("metrics")
    if not isinstance(metrics, list):
        raise ValueError("Risposta non valida da elliot-evaluator (/metrics/supported)")
    return metrics


async def get_supported_elliot_metrics() -> list[ElliotSupportedMetric]:
    try:
        raw_metrics = await asyncio.to_thread(
            _fetch_supported_metrics_sync,
            settings.ELLIOT_SERVICE_URL,
        )
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Servizio di valutazione Elliot non raggiungibile: {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return [ElliotSupportedMetric(**item) for item in raw_metrics]


async def create_elliot_proxy_experiment(
    *,
    pipeline_uuid: UUID,
    model_uuid: UUID,
    current_user: User,
    recs_file: UploadFile,
    train_file: UploadFile,
    test_file: UploadFile,
    metrics_raw: str,
    cutoffs_raw: str,
    relevance_threshold: float = 0.0,
    split: Split = Split.TEST,
    run_name: str | None = None,
    seed: int | None = None,
    notes: str | None = None,
    training_config_raw: str | None = None,
    team_uuid: UUID | None = None,
) -> ExperimentPublic:
    if not math.isfinite(relevance_threshold):
        raise HTTPException(
            status_code=422,
            detail="relevance_threshold deve essere un numero finito",
        )

    training_config = _parse_training_config(training_config_raw)
    metrics = _parse_metrics_list(metrics_raw)
    cutoffs = _parse_cutoffs_list(cutoffs_raw)

    exp_create = ExperimentCreate(
        pipeline_uuid=pipeline_uuid,
        model_uuid=model_uuid,
        team_uuid=team_uuid,
        run_name=run_name.strip() if run_name and run_name.strip() else None,
        seed=seed,
        notes=notes.strip() if notes and notes.strip() else None,
        training_config=training_config,
    )
    pipeline, dataset_version, dataset = await _resolve_pipeline_dataset_and_version(
        exp_create
    )
    model = await get_ml_model_by_uuid(model_uuid)
    team_id = await _resolve_team_id(team_uuid)

    exp_uuid = uuid4()
    shared_base = Path(settings.ELLIOT_SHARED_DIR)
    exp_dir = shared_base / "experiments" / str(exp_uuid)
    exp_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(shared_base / "experiments", 0o755)
        os.chmod(exp_dir, 0o755)

    try:
        recs_filename = await _stream_upload_to_path(
            recs_file, exp_dir / "recs.tsv", "recs_file"
        )
        train_filename = await _stream_upload_to_path(
            train_file, exp_dir / "train.tsv", "train_file"
        )
        test_filename = await _stream_upload_to_path(
            test_file, exp_dir / "test.tsv", "test_file"
        )
    except Exception:
        for child in exp_dir.glob("*"):
            with contextlib.suppress(OSError):
                child.unlink()
        with contextlib.suppress(OSError):
            exp_dir.rmdir()
        raise

    eval_info = ElliotEvaluationInfo(
        metrics=metrics,
        cutoffs=cutoffs,
        relevance_threshold=relevance_threshold,
        split=split.value,
        recs_filename=recs_filename,
        train_filename=train_filename,
        test_filename=test_filename,
    )
    artifacts = Artifacts(predictions_path=str(exp_dir / "recs.tsv"))

    exp = Experiment(
        uuid=exp_uuid,
        pipeline_id=pipeline.id,
        dataset_version_id=dataset_version.id,
        dataset_id=dataset.id,
        model_id=model.id,
        submitted_by_user_id=current_user.id,
        team_id=team_id,
        run_name=exp_create.run_name,
        status=Status.QUEUED,
        training_config=training_config,
        seed=seed,
        notes=exp_create.notes,
        artifacts=artifacts,
        elliot_evaluation=eval_info,
    )
    await exp.create()

    return ExperimentPublic(
        uuid=exp.uuid,
        dataset_uuid=dataset.uuid,
        dataset_version_uuid=dataset_version.uuid,
        pipeline_uuid=pipeline.uuid,
        model_uuid=model.uuid,
        team_uuid=team_uuid,
        submitted_by_user_uuid=current_user.uuid,
        run_name=exp.run_name,
        status=exp.status,
        training_config=exp.training_config,
        seed=exp.seed,
        notes=exp.notes,
        code=exp.code,
        artifacts=exp.artifacts,
        elliot_evaluation=exp.elliot_evaluation,
        created_at=exp.created_at,
        finished_at=exp.finished_at,
    )


def _post_elliot_proxy_sync(
    base_url: str,
    payload: dict[str, Any],
    timeout_seconds: int,
) -> tuple[int, dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/evaluate/proxy"
    resp = requests.post(url, json=payload, timeout=timeout_seconds)
    try:
        body = resp.json()
    except ValueError:
        body = {"detail": resp.text or f"HTTP {resp.status_code}"}
    return resp.status_code, body


def _parse_split_enum(raw: str | None) -> Split:
    if raw and raw.strip().lower() == "validation":
        return Split.VALIDATION
    return Split.TEST


def _parse_direction_enum(raw: str | None) -> Direction:
    if raw and raw.strip().lower() == "min":
        return Direction.MIN
    return Direction.MAX


async def process_elliot_proxy_evaluation(experiment_uuid: UUID) -> None:
    exp = await Experiment.find_one(Experiment.uuid == experiment_uuid)
    if exp is None or exp.elliot_evaluation is None:
        return

    exp_dir = Path(settings.ELLIOT_SHARED_DIR) / "experiments" / str(exp.uuid)
    eval_info = exp.elliot_evaluation

    try:
        exp.status = Status.RUNNING
        eval_info.error_message = None
        await exp.save()

        dataset_version = await DatasetVersion.get(exp.dataset_version_id)
        if dataset_version is None:
            raise RuntimeError("DatasetVersion associata all'esperimento non trovata")

        dataset = await Dataset.get(dataset_version.dataset_id)
        if dataset is None:
            raise RuntimeError("Dataset associato all'esperimento non trovato")

        pipeline = await Pipeline.get(exp.pipeline_id) if exp.pipeline_id else None

        threshold_val: int | float = (
            int(eval_info.relevance_threshold)
            if float(eval_info.relevance_threshold).is_integer()
            else float(eval_info.relevance_threshold)
        )
        elliot_timeout = max(60, settings.ELLIOT_REQUEST_TIMEOUT_SECONDS - 30)
        payload: dict[str, Any] = {
            "dataset_name": _slugify_dataset_name(dataset.name),
            "train_path": str(exp_dir / "train.tsv"),
            "test_path": str(exp_dir / "test.tsv"),
            "recs_path": str(exp_dir / "recs.tsv"),
            "metrics": eval_info.metrics,
            "cutoffs": eval_info.cutoffs,
            "top_k": max(eval_info.cutoffs),
            "relevance_threshold": threshold_val,
            "split": eval_info.split,
            "timeout_seconds": elliot_timeout,
        }

        status_code, body = await asyncio.to_thread(
            _post_elliot_proxy_sync,
            settings.ELLIOT_SERVICE_URL,
            payload,
            settings.ELLIOT_REQUEST_TIMEOUT_SECONDS,
        )

        if status_code != 200:
            detail = body.get("detail") or f"Errore Elliot (HTTP {status_code})"
            if body.get("log_tail"):
                eval_info.log_tail = str(body["log_tail"])
            elif body.get("stderr_tail"):
                eval_info.log_tail = str(body["stderr_tail"])
            raise RuntimeError(str(detail))

        raw_metrics = body.get("metrics")
        if not isinstance(raw_metrics, list) or not raw_metrics:
            raise RuntimeError("Elliot non ha restituito alcuna metrica")

        await Metric.find(Metric.experiment_id == exp.id).delete()

        metrics_to_insert: list[Metric] = []
        for item in raw_metrics:
            metrics_to_insert.append(
                Metric(
                    experiment_id=exp.id,
                    dataset_id=dataset.id,
                    dataset_version_id=dataset_version.id,
                    pipeline_id=pipeline.id if pipeline else None,
                    model_id=exp.model_id,
                    submitted_by_user_id=exp.submitted_by_user_id,
                    team_id=exp.team_id,
                    split=_parse_split_enum(item.get("split") or eval_info.split),
                    metric=str(item["metric"]),
                    k=int(item["k"]) if item.get("k") is not None else None,
                    value=float(item["value"]),
                    direction=_parse_direction_enum(item.get("direction")),
                )
            )

        await Metric.insert_many(metrics_to_insert)

        duration = body.get("duration_seconds")
        eval_info.duration_seconds = (
            float(duration) if isinstance(duration, (int, float)) else None
        )
        if body.get("log_tail"):
            eval_info.log_tail = str(body["log_tail"])
        eval_info.error_message = None
        exp.elliot_evaluation = eval_info
        exp.status = Status.FINISHED
        exp.finished_at = datetime.now(UTC)
        await exp.save()

    except Exception as exc:  # noqa: BLE001 - persist failure details on Experiment
        eval_info.error_message = str(exc)
        exp.elliot_evaluation = eval_info
        exp.status = Status.FAILED
        exp.finished_at = datetime.now(UTC)
        await exp.save()

    finally:
        # Remove temporary split uploads after evaluation; keep recs.tsv artifact.
        for temp_split in ("train.tsv", "test.tsv"):
            with contextlib.suppress(OSError):
                (exp_dir / temp_split).unlink()
