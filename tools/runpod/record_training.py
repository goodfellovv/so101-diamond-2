"""Record native LeRobot metrics and completed checkpoints without an external tracker."""

import csv
import json
import logging
import math
import sys
from pathlib import Path


def write_json(path: Path, value: object) -> None:
    pending = path.with_name(f".{path.name}.partial")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def main(output: Path, *, loss_csv: Path | None = None, checkpoint_validator=None) -> None:
    from lerobot.scripts import lerobot_train
    from lerobot.utils.logging_utils import MetricsTracker

    from so101_diamond import configuration_diamond_act  # noqa: F401

    log_factory = logging.getLogRecordFactory()
    update_last = lerobot_train.update_last_checkpoint
    samples = []
    checkpoints = []
    stream = None
    writer = None

    def record(*args, **kwargs):
        nonlocal stream, writer
        entry = log_factory(*args, **kwargs)
        if isinstance(entry.msg, MetricsTracker):
            metrics = entry.msg.to_dict()
            if "loss" in metrics and (not samples or metrics["steps"] > samples[-1]["steps"]):
                samples.append({
                    key: value if math.isfinite(value) else None
                    for key, value in metrics.items()
                })
                write_json(output / "loss.json", samples)
                if loss_csv is not None:
                    if stream is None:
                        stream = loss_csv.open("x", newline="")
                        writer = csv.DictWriter(stream, fieldnames=list(samples[-1]))
                        writer.writeheader()
                    writer.writerow(samples[-1])
                    stream.flush()
        return entry

    def checkpoint_ready(path: Path) -> None:
        update_last(path)
        weights = path / "pretrained_model" / "model.safetensors"
        metadata = path / "training_state" / "training_step.json"
        saved_step = json.loads(metadata.read_text())["step"]
        if weights.stat().st_size == 0 or saved_step != int(path.name):
            raise RuntimeError(f"Incomplete training checkpoint {path}")
        if checkpoint_validator is not None:
            checkpoint_validator(path, saved_step)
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
        if stream is not None:
            stream.close()


if __name__ == "__main__":
    main(Path(sys.argv.pop(1)))
