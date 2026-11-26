"""Canonical configuration, hyperparameters, and environment utilities for ADFlow-KD."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
FIGURES_DIR = ROOT_DIR / "figures"

CIFAR100_MEAN: tuple[float, float, float] = (0.5071, 0.4867, 0.4408)
CIFAR100_STD: tuple[float, float, float] = (0.2675, 0.2565, 0.2761)
NUM_CLASSES = 100

SEEDS: tuple[int, ...] = (42, 123, 456)
MAIN_METHODS: tuple[str, ...] = (
    "student_ce",
    "kd_fwd",
    "fitnets_unif",
    "kd_noise",
    "dkd",
    "adflow_kd",
)
PARITY_METHODS: tuple[str, ...] = (
    "student_ce",
    "kd_fwd",
    "fitnets_unif",
    "kd_noise",
    "dkd",
)
CORE_METHODS: tuple[str, ...] = ("kd_fwd", "fitnets_unif", "dkd", "adflow_kd")
WRN_METHODS: tuple[str, ...] = ("student_ce", "kd_fwd", "fitnets_unif", "dkd", "adflow_kd")


@dataclass(frozen=True)
class PairSpec:
    teacher: str
    student: str
    teacher_ckpt: str
    knots_file: str


PAIRS: dict[str, PairSpec] = {
    "pair1": PairSpec(
        teacher="preact_resnet110",
        student="preact_resnet32",
        teacher_ckpt="checkpoints/teacher_preact_resnet110.pt",
        knots_file="results/teachers/knots_pair1.json",
    ),
    "pair1b": PairSpec(
        teacher="preact_resnet110",
        student="preact_resnet20",
        teacher_ckpt="checkpoints/teacher_preact_resnet110.pt",
        knots_file="results/teachers/knots_pair1b.json",
    ),
    "pair1c": PairSpec(
        teacher="preact_resnet110",
        student="preact_resnet44",
        teacher_ckpt="checkpoints/teacher_preact_resnet110.pt",
        knots_file="results/teachers/knots_pair1c.json",
    ),
    "pair2": PairSpec(
        teacher="preact_wrn52_2",
        student="preact_wrn22_2",
        teacher_ckpt="checkpoints/teacher_preact_wrn52_2.pt",
        knots_file="results/teachers/knots_pair2.json",
    ),
}

# Shared training hyperparameters
BATCH_SIZE = 128
BASE_LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
WARMUP_EPOCHS = 5
TEACHER_EPOCHS = 200
STUDENT_BASE_EPOCHS = 120

# Distillation defaults
ALPHA_KD = 0.9
TAU_KD = 4.0
LAMBDA_FLOW = 1.0
BETA_FLOW = 1.0
GAMMA_DIR = 0.1
NOISE_EPS = 0.05
DKD_ALPHA = 1.0
DKD_BETA = 8.0
DKD_WARMUP_EPOCHS = 20


def set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT_DIR),
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
        )
        return out.strip()
    except Exception:
        return "unknown"


def get_hardware_info() -> dict[str, Any]:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_mb = round(props.total_memory / (1024.0**2), 1)
        cuda_ver = str(torch.version.cuda)
    else:
        gpu_name = "cpu"
        vram_mb = 0.0
        cuda_ver = "none"
    return {
        "gpu_name": gpu_name,
        "vram_total_mb": vram_mb,
        "torch_version": torch.__version__,
        "cuda_version": cuda_ver,
    }


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
