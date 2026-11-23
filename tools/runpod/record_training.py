"""Record native LeRobot metrics and completed checkpoints without an external tracker."""

import json
import logging
import math
import sys
from pathlib import Path


def write_json(path: Path, value: object) -> None:
    pending = path.with_name(f".{path.name}.partial")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def _checkpoint_step(path: Path) -> int:
    weights = path / "pretrained_model" / "model.safetensors"
    metadata = path / "training_state" / "training_step.json"
    saved_step = json.loads(metadata.read_text())["step"]
    if weights.stat().st_size == 0 or saved_step != int(path.name):
        raise RuntimeError(f"Incomplete training checkpoint {path}")
    return saved_step


def main(output: Path, *, resume_from: Path | None = None) -> None:
    from lerobot.scripts import lerobot_train
    from lerobot.utils.logging_utils import MetricsTracker

    from so101_diamond import configuration_diamond_act  # noqa: F401

    log_factory = logging.getLogRecordFactory()
    update_last = lerobot_train.update_last_checkpoint
    samples = []
    checkpoints = []
    if resume_from is not None:
        resume_from = resume_from.resolve()
        checkpoint = str(resume_from.relative_to(output.resolve()))
        step = _checkpoint_step(resume_from)
        loss_path = output / "loss.json"
        mark_path = output / "checkpoints.json"
        if loss_path.is_file():
            samples = [row for row in json.loads(loss_path.read_text()) if row["steps"] <= step]
        if mark_path.is_file():
            checkpoints = [
                mark for mark in json.loads(mark_path.read_text()) if int(Path(mark).name) <= step
            ]
        if checkpoint not in checkpoints:
            checkpoints.append(checkpoint)

    def record(*args, **kwargs):
        entry = log_factory(*args, **kwargs)
        if isinstance(entry.msg, MetricsTracker):
            metrics = entry.msg.to_dict()
            if "loss" in metrics and (not samples or metrics["steps"] > samples[-1]["steps"]):
                samples.append({
                    key: value if math.isfinite(value) else None
                    for key, value in metrics.items()
                })
                write_json(output / "loss.json", samples)
        return entry

    def checkpoint_ready(path: Path) -> None:
        update_last(path)
        _checkpoint_step(path)
        checkpoints.append(str(path.relative_to(output)))
        write_json(output / "checkpoints.json", checkpoints)

    write_json(output / "loss.json", samples)
    write_json(output / "checkpoints.json", checkpoints)
    logging.setLogRecordFactory(record)
    lerobot_train.update_last_checkpoint = checkpoint_ready
    try:
        lerobot_train.main()
    finally:
        logging.setLogRecordFactory(log_factory)
        lerobot_train.update_last_checkpoint = update_last


if __name__ == "__main__":
    main(Path(sys.argv.pop(1)))
