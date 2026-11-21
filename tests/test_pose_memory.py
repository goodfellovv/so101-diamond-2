import numpy as np
import pytest

from so101_diamond.joint_history import _past_indices


def test_pose_memory_matches_dataset_ages_across_async_slots():
    torch = pytest.importorskip("torch")

    from so101_diamond.pose_memory import POSE_AGES, PoseMemory

    period = 4
    memory = PoseMemory(period)
    episodes = np.repeat(np.arange(3), [24, 24, 24])
    offline = _past_indices(episodes, POSE_AGES)
    # Slot 0 completes its first six queries while slot 1 is still active.
    for step in range(0, 36, period):
        frames = [step if step < 24 else step + 24, min(24 + step, 44)]
        if step == 24:
            memory.reset(0)
        slots = [0, 1] if step < 24 else [0]
        frames = frames[: len(slots)]
        predictions = torch.tensor(frames, dtype=torch.float32)[:, None, None]
        actual = memory.update(predictions, slots)
        np.testing.assert_array_equal(actual[:, :, 0, 0].numpy(), offline[frames])


def test_pose_memory_validates_cadence_and_frozen_source(tmp_path):
    pytest.importorskip("torch")

    from so101_diamond.cube_labels import POSE_SIZE
    from so101_diamond.pose_memory import (
        POSE_AGES,
        POSE_MEMORY_SCHEMA,
        PoseMemory,
        read_sidecar,
        source_hash,
    )
    from so101_diamond.scene import CUBE_COUNT

    with pytest.raises(ValueError, match="observation period dividing eight"):
        PoseMemory(3)
    encoder = tmp_path / "encoder.safetensors"
    encoder.write_bytes(b"source weights")
    sidecar = tmp_path / "history.npz"
    values = np.zeros((5, len(POSE_AGES), CUBE_COUNT, POSE_SIZE), dtype=np.float32)
    np.savez(sidecar, history=values, encoder_sha256=source_hash(encoder))
    with pytest.raises(ValueError, match="Regenerate pose memory"):
        read_sidecar(sidecar, encoder)
    np.savez(
        sidecar,
        history=values,
        encoder_sha256=source_hash(encoder),
        schema=POSE_MEMORY_SCHEMA,
    )
    np.testing.assert_array_equal(read_sidecar(sidecar, encoder).numpy(), values)
    encoder.write_bytes(b"new weights")
    with pytest.raises(ValueError, match="different pose encoder"):
        read_sidecar(sidecar, encoder)


def test_rgb_float_preserves_already_normalized_still_images():
    torch = pytest.importorskip("torch")

    from so101_diamond.pose_memory import rgb_float

    image = torch.tensor([0, 51, 128, 255], dtype=torch.uint8)
    expected = image.float() / 255
    torch.testing.assert_close(rgb_float(image), expected, atol=0, rtol=0)
    torch.testing.assert_close(rgb_float(expected), expected, atol=0, rtol=0)
