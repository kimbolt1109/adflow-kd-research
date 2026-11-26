"""M08: Pretrain Teacher networks (PreAct-RN110 & PreAct-WRN52-2) and calibrate DP depth knots."""

from __future__ import annotations

from pathlib import Path

import torch

from src.config import (
    BATCH_SIZE,
    DATA_DIR,
    PAIRS,
    TEACHER_EPOCHS,
    atomic_write_json,
)
from src.data.cifar100 import CIFAR100BatchPreprocessor, load_cifar100_loaders
from src.models.preact_resnet import build_model
from src.models.teacher_extractor import TeacherAdjointExtractor
from src.train import parse_args, run_training


def calibrate_pair(pair_key: str, device: torch.device) -> None:
    pair = PAIRS[pair_key]
    out_path = Path(pair.knots_file)
    if out_path.exists():
        print(f"[SKIP_KNOTS] {out_path}")
        return

    teacher = build_model(pair.teacher).to(device)
    state = torch.load(pair.teacher_ckpt, map_location=device, weights_only=True)
    teacher.load_state_dict(state.get("model_state", state))
    student = build_model(pair.student)
    student_ks = student.identity_blocks_per_stage

    train_loader, _, _ = load_cifar100_loaders(data_dir=DATA_DIR, batch_size=BATCH_SIZE, seed=0)
    pre = CIFAR100BatchPreprocessor(device)

    class _PreLoader:
        def __iter__(self):
            for x_u8, y in train_loader:
                yield pre(x_u8, train=False), y

    extractor = TeacherAdjointExtractor(teacher)
    cal = extractor.calibrate_knots(_PreLoader(), student_ks=student_ks, max_samples=2048, device=device)  # type: ignore[arg-type]
    cal["pair"] = pair_key
    cal["teacher"] = pair.teacher
    cal["student"] = pair.student
    atomic_write_json(out_path, cal)
    print(
        f"[KNOTS {pair_key}] adaptive={cal['adaptive_knots']} "
        f"unif={cal['uniform_knots']} eta_stage={[round(e, 3) for e in cal['eta_per_stage']]}"
    )


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teachers = [
        (
            "preact_resnet110",
            "checkpoints/teacher_preact_resnet110.pt",
            "results/teachers/preact_resnet110.json",
        ),
        (
            "preact_wrn52_2",
            "checkpoints/teacher_preact_wrn52_2.pt",
            "results/teachers/preact_wrn52_2.json",
        ),
    ]
    for arch, ckpt, out_json in teachers:
        args = parse_args(
            [
                "--exp-id",
                f"teacher_{arch}",
                "--group",
                "teachers",
                "--mode",
                "teacher",
                "--arch",
                arch,
                "--seed",
                "42",
                "--epochs",
                str(TEACHER_EPOCHS),
                "--ckpt-path",
                ckpt,
                "--out-json",
                out_json,
                "--eval-every",
                "2",
            ]
        )
        run_training(args)

    for pair_key in ("pair1", "pair1b", "pair1c", "pair2"):
        calibrate_pair(pair_key, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
