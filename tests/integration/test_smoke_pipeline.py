"""Integration smoke test: 1-epoch 2%-data run for every distillation method on CUDA."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import MAIN_METHODS
from src.train import parse_args, run_training


def test_smoke_all_methods_and_idempotent_skip(tmp_path: Path) -> None:
    for method in MAIN_METHODS:
        out_json = tmp_path / f"{method}_smoke.json"
        ckpt = tmp_path / f"{method}_smoke.pt"
        args = parse_args(
            [
                "--exp-id",
                f"smoke_{method}",
                "--group",
                "smoke",
                "--pair",
                "pair1b",
                "--method",
                method,
                "--seed",
                "42",
                "--epochs",
                "1",
                "--data-fraction",
                "0.02",
                "--out-json",
                str(out_json),
                "--ckpt-path",
                str(ckpt),
                "--skip-latency",
                "--allow-random-teacher",
            ]
        )
        res = run_training(args)
        assert res["status"] == "complete"
        assert res["eval"]["best_val_test_acc"] >= 0.0
        assert res["train_stats"]["cum_train_gpu_sec"] > 0.0
        assert res["train_stats"]["peak_vram_mb"] < 3200.0
        assert ckpt.exists()

        # Verify idempotent skip returns exact cached JSON without re-running
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        res2 = run_training(args)
        assert res2["timestamp_utc"] == cached["timestamp_utc"]
