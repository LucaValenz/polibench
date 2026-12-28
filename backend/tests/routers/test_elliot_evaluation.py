import asyncio
from pathlib import Path
from typing import Any

import pytest
from httpx import AsyncClient

from app.config.config import settings
from app.services import elliot_evaluation

API = settings.API_V1_STR


async def _setup_pipeline_and_model(
    client: AsyncClient,
    headers: dict[str, str],
) -> tuple[str, str, str, str]:
    ds_resp = await client.post(
        f"{API}/datasets",
        json={"name": "MovieLens 1M", "task": "ranking"},
        headers=headers,
    )
    assert ds_resp.status_code == 200
    dataset_uuid = ds_resp.json()["uuid"]

    ver_resp = await client.post(
        f"{API}/datasets/{dataset_uuid}/versions",
        json={
            "version": "1.0",
            "status": "ready",
            "pipeline_yaml_raw": (
                "pipeline:\n  - name: split\n    operation: random_split"
            ),
        },
        headers=headers,
    )
    assert ver_resp.status_code == 200
    version_uuid = ver_resp.json()["uuid"]

    pip_resp = await client.get(f"{API}/dataset-versions/{version_uuid}/pipelines")
    assert pip_resp.status_code == 200
    pipeline_uuid = pip_resp.json()[0]["uuid"]

    mod_resp = await client.post(
        f"{API}/ml-models",
        json={
            "name": "ItemKNN",
            "family": "neighborhood",
            "hyperparams_schema": [
                {"name": "neighbors", "type": "int", "default": 50, "required": True},
                {"name": "similarity", "type": "string", "default": "cosine"},
            ],
        },
        headers=headers,
    )
    assert mod_resp.status_code == 200
    model_uuid = mod_resp.json()["uuid"]
    return dataset_uuid, version_uuid, pipeline_uuid, model_uuid


@pytest.mark.anyio
async def test_get_elliot_supported_metrics(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fetch(_base_url: str) -> list[dict[str, Any]]:
        return [
            {
                "elliot_name": "nDCG",
                "polibench_base": "ndcg",
                "direction": "max",
                "category": "accuracy",
                "cutoff_dependent": True,
            },
            {
                "elliot_name": "RMSE",
                "polibench_base": "rmse",
                "direction": "min",
                "category": "rating",
                "cutoff_dependent": False,
            },
        ]

    monkeypatch.setattr(elliot_evaluation, "_fetch_supported_metrics_sync", fake_fetch)

    resp = await client.get(f"{API}/elliot/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 2
    assert data[0]["elliot_name"] == "nDCG"
    assert data[1]["direction"] == "min"


@pytest.mark.anyio
async def test_evaluate_proxy_async_flow_and_leaderboard(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(settings, "ELLIOT_SHARED_DIR", str(tmp_path))

    captured_payload: dict[str, Any] = {}

    def fake_post(
        _base_url: str,
        payload: dict[str, Any],
        _timeout: int,
    ) -> tuple[int, dict[str, Any]]:
        captured_payload.update(payload)
        assert Path(payload["train_path"]).is_file()
        assert Path(payload["test_path"]).is_file()
        assert Path(payload["recs_path"]).is_file()
        return (
            200,
            {
                "status": "completed",
                "elliot_version": "0.3.1",
                "duration_seconds": 12.34,
                "relevance_threshold": 0,
                "metrics": [
                    {
                        "metric": "ndcg@10",
                        "elliot_metric": "nDCG",
                        "k": 10,
                        "value": 0.2956515555727667,
                        "split": "test",
                        "direction": "max",
                    },
                    {
                        "metric": "recall@10",
                        "elliot_metric": "Recall",
                        "k": 10,
                        "value": 0.1418589323475102,
                        "split": "test",
                        "direction": "max",
                    },
                ],
                "log_tail": "Start experiment\nEnd experiment",
            },
        )

    monkeypatch.setattr(elliot_evaluation, "_post_elliot_proxy_sync", fake_post)

    dataset_uuid, version_uuid, pipeline_uuid, model_uuid = (
        await _setup_pipeline_and_model(client, superuser_token_headers)
    )

    resp = await client.post(
        f"{API}/experiments/evaluate-proxy",
        data={
            "pipeline_uuid": pipeline_uuid,
            "model_uuid": model_uuid,
            "run_name": "itemknn-golden",
            "seed": "42",
            "training_config": '{"neighbors": 50, "similarity": "cosine"}',
            "metrics": '["nDCG", "Recall"]',
            "cutoffs": "10",
            "relevance_threshold": "0",
            "split": "test",
        },
        files={
            "recs_file": ("recs.tsv", b"1\t364\t32.11\n", "text/tab-separated-values"),
            "train_file": ("train.tsv", b"1\t1193\t5\t978300760\n", "text/plain"),
            "test_file": ("test.tsv", b"1\t364\t5\t978302000\n", "text/plain"),
        },
        headers=superuser_token_headers,
    )
    assert resp.status_code == 202
    created = resp.json()
    exp_uuid = created["uuid"]
    assert created["training_config"] == {"neighbors": 50, "similarity": "cosine"}
    assert created["elliot_evaluation"]["metrics"] == ["nDCG", "Recall"]
    assert created["elliot_evaluation"]["cutoffs"] == [10]

    # Wait briefly for BackgroundTasks completion.
    await asyncio.sleep(0.1)

    detail_resp = await client.get(
        f"{API}/experiments/{exp_uuid}",
        headers=superuser_token_headers,
    )
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["status"] == "finished"
    assert detail["finished_at"] is not None
    assert detail["elliot_evaluation"]["duration_seconds"] == 12.34
    assert "End experiment" in detail["elliot_evaluation"]["log_tail"]
    assert captured_payload["dataset_name"] == "MovieLens_1M"

    # Temporary split files are cleaned up while recs.tsv artifact is kept.
    exp_dir = tmp_path / "experiments" / exp_uuid
    assert (exp_dir / "recs.tsv").is_file()
    assert not (exp_dir / "train.tsv").exists()
    assert not (exp_dir / "test.tsv").exists()

    # Metrics are stored and visible in the Leaderboard.
    lb_resp = await client.get(
        f"{API}/leaderboard",
        params={
            "dataset_uuid": dataset_uuid,
            "dataset_version_uuid": version_uuid,
            "pipeline_uuid": pipeline_uuid,
            "metric": "ndcg@10",
            "split": "test",
        },
    )
    assert lb_resp.status_code == 200
    lb = lb_resp.json()
    assert len(lb) == 1
    assert lb[0]["experiment_uuid"] == exp_uuid
    assert lb[0]["value"] == pytest.approx(0.2956515555727667)
    assert lb[0]["training_config"] == {"neighbors": 50, "similarity": "cosine"}


@pytest.mark.anyio
async def test_evaluate_proxy_marks_experiment_failed_on_elliot_error(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(settings, "ELLIOT_SHARED_DIR", str(tmp_path))

    def fake_post_fail(
        _base_url: str,
        _payload: dict[str, Any],
        _timeout: int,
    ) -> tuple[int, dict[str, Any]]:
        return (
            422,
            {
                "detail": "Metriche Elliot non supportate in simple_metrics: BadMetric",
            },
        )

    monkeypatch.setattr(elliot_evaluation, "_post_elliot_proxy_sync", fake_post_fail)

    _, _, pipeline_uuid, model_uuid = await _setup_pipeline_and_model(
        client, superuser_token_headers
    )

    resp = await client.post(
        f"{API}/experiments/evaluate-proxy",
        data={
            "pipeline_uuid": pipeline_uuid,
            "model_uuid": model_uuid,
            "metrics": '["BadMetric"]',
            "cutoffs": "[10]",
        },
        files={
            "recs_file": ("recs.tsv", b"1\t2\t0.9\n", "text/plain"),
            "train_file": ("train.tsv", b"1\t3\t5\n", "text/plain"),
            "test_file": ("test.tsv", b"1\t2\t5\n", "text/plain"),
        },
        headers=superuser_token_headers,
    )
    assert resp.status_code == 202
    exp_uuid = resp.json()["uuid"]

    await asyncio.sleep(0.1)

    detail_resp = await client.get(
        f"{API}/experiments/{exp_uuid}",
        headers=superuser_token_headers,
    )
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["status"] == "failed"
    assert "BadMetric" in detail["elliot_evaluation"]["error_message"]


@pytest.mark.anyio
async def test_evaluate_proxy_rejects_empty_file_and_invalid_cutoffs(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(settings, "ELLIOT_SHARED_DIR", str(tmp_path))
    _, _, pipeline_uuid, model_uuid = await _setup_pipeline_and_model(
        client, superuser_token_headers
    )

    empty_resp = await client.post(
        f"{API}/experiments/evaluate-proxy",
        data={
            "pipeline_uuid": pipeline_uuid,
            "model_uuid": model_uuid,
            "metrics": '["nDCG"]',
            "cutoffs": "[10]",
        },
        files={
            "recs_file": ("recs.tsv", b"", "text/plain"),
            "train_file": ("train.tsv", b"1\t3\t5\n", "text/plain"),
            "test_file": ("test.tsv", b"1\t2\t5\n", "text/plain"),
        },
        headers=superuser_token_headers,
    )
    assert empty_resp.status_code == 422

    bad_cutoff_resp = await client.post(
        f"{API}/experiments/evaluate-proxy",
        data={
            "pipeline_uuid": pipeline_uuid,
            "model_uuid": model_uuid,
            "metrics": '["nDCG"]',
            "cutoffs": "[-5]",
        },
        files={
            "recs_file": ("recs.tsv", b"1\t2\t0.9\n", "text/plain"),
            "train_file": ("train.tsv", b"1\t3\t5\n", "text/plain"),
            "test_file": ("test.tsv", b"1\t2\t5\n", "text/plain"),
        },
        headers=superuser_token_headers,
    )
    assert bad_cutoff_resp.status_code == 422
