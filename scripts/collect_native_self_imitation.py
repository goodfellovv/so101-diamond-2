"""Capture and render fifteen archived strict successes using the original native ACT."""

import argparse
import json
import shutil
from hashlib import file_digest, sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from collect_native_down_turn import _native_prefixes
from native_held_release import write_json

from so101_diamond import macro_rollout
from so101_diamond.learning import SPLIT_SIZE, TASK
from so101_diamond.macro_labels import _save
from so101_diamond.recovery import STATE_SPEC, _integration, _restore
from so101_diamond.scene import CAMERAS, JOINTS
from so101_diamond.sim import FPS, HOLD_STEPS, IMAGE_SIZE, DiamondSim

ORDER = (885124, 884116, 885102, 884115, 885101, 884105, 885127, 884122,
         885117, 885106, 884110, 884132, 884100, 884107, 884123)
ARCHIVE_SHA = {
    "grid": "c7f7c595d69562d5cadd23dbb731ea12623ad25060d6f0d6a83e13bec28856e0",
    "continuous": "1c2e6a1b760c57fb8128c8244f3ba515e1b978bc05952c297a8558231262ea32",
}
WITNESSED = {884116, 884105, 884122, 884107, 884123}
CAMERA_KEYS = tuple(f"observation.images.{name}" for name in CAMERAS)
STATE = "observation.state"
DISK_FLOOR = 1024**3


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def disk_guard(root):
    if shutil.disk_usage(root).free < DISK_FLOOR:
        raise RuntimeError("The run requires at least 1 GiB available disk")


def raw_images(observation):
    return {key: sha256(observation[key].tobytes()).hexdigest() for key in CAMERA_KEYS}


def cohort(args):
    rows, witnesses, observers = {}, {}, None
    for domain, checksum in ARCHIVE_SHA.items():
        folder = args.archive / domain
        manifest = folder / "generation.json"
        if digest(manifest) != checksum:
            raise ValueError(f"The fixed {domain} success manifest changed")
        archive = json.loads(manifest.read_text())
        if (
            archive["split"] != "train"
            or archive["domain"] != domain
            or Path(archive["bundle"]).resolve() != args.bundle.resolve()
            or (archive["query_cadence"], archive["prefix_ticks"], archive["window_ticks"])
            != (6, 3600, 320)
            or (observers is not None and observers != archive["observers"])
        ):
            raise ValueError(f"Unexpected native evaluation provenance in {domain}")
        observers = archive["observers"]
        for row in archive["trials"]:
            seed = row["seed"]
            if seed in ORDER:
                if not row["success"] or row["domain"] != domain or not 0 <= seed < SPLIT_SIZE:
                    raise ValueError(f"Unverified training success at seed {seed}")
                rows[seed] = row
        for row in archive["episodes"]:
            if row["seed"] in ORDER:
                seed = row["seed"]
                if (
                    seed in witnesses
                    or not row["stock_episode_success"]
                    or row["stock_executed_ticks"] != 320
                    or row["witness_steps"] != 320
                ):
                    raise ValueError(f"Unexpected tape length or ambiguity at seed {seed}")
                witnesses[seed] = (row["prefix_steps"], folder / row["snapshot"], folder / row["witness"])
    if set(rows) != set(ORDER) or witnesses.keys() != WITNESSED:
        raise ValueError("The archived cohort or witness identities changed")
    protected = {}
    for path in args.protected_seeds:
        seeds = json.loads(path.read_text())
        if not isinstance(seeds, list) or not all(type(seed) is int for seed in seeds):
            raise ValueError(f"Expected a list of physical seed families in {path}")
        if set(rows) & set(seeds):
            raise ValueError(f"Self-imitation duplicates families in {path}")
        protected[str(path)] = digest(path)
    return rows, witnesses, observers, protected


class FullTape(macro_rollout._MacroRollout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial = _integration(self.sim)
        self.initial_hold = self.sim._hold
        self.joints = [self.sim.state.copy()]
        self.controls = []
        self.image_receipt = None

    def observe(self, renderer=None):
        result = super().observe(renderer)
        if self.steps == 0 and self.image_receipt is None:
            self.image_receipt = raw_images(result)
        return result

    def _step_success(self, assembly_succeeded):
        self.controls.append(self.sim.data.ctrl[self.sim.actions].copy())
        self.joints.append(self.sim.state.copy())
        return super()._step_success(assembly_succeeded)

    def run_predictions(self, predictions):
        result = super().run_predictions(predictions)
        if result is not None and result["success"]:
            if len(self.controls) != self.steps or self.image_receipt is None:
                raise RuntimeError(f"The successful tape is incomplete for seed {self.seed}")
            self.candidates[self.seed] = ({
                "state_spec": np.asarray(int(STATE_SPEC)),
                "initial": self.initial,
                "terminal": _integration(self.sim),
                "initial_hold": np.asarray(self.initial_hold),
                "terminal_hold": np.asarray(self.sim._hold),
                "actuators_rad": np.stack(self.controls),
                "joint_samples_rad": np.stack(self.joints),
            }, self.image_receipt)
        return result


def capture(args):
    rows, witnesses, observers, protected = cohort(args)
    records, bad = {}, []
    options = SimpleNamespace(bundle=args.bundle, device="cuda", witness_steps=320,
                              min_pinch_height_mm=55, **{k: Path(v) for k, v in observers.items()})
    groups = dict.fromkeys((rows[seed]["domain"], rows[seed]["group"]) for seed in ORDER)
    for domain, group in groups:
        disk_guard(args.run)
        options.domain = domain
        seeds = tuple(seed for seed in ORDER if (rows[seed]["domain"], rows[seed]["group"]) == (domain, group))
        tapes, trials = _native_prefixes(options, seeds, watch=FullTape, group=group)
        if {row["seed"] for row in trials} != set(seeds):
            raise ValueError("Native evaluator returned unexpected identities")
        for trial in trials:
            trial = json.loads(json.dumps(trial))
            seed = trial["seed"]
            before = {k: v for k, v in rows[seed].items() if k != "selector_capture"}
            if trial != before or seed not in tapes:
                bad.append({"seed": seed, "expected": before, "actual": trial})
                continue
            tape, images = tapes[seed]
            if seed in witnesses:
                frame, _, path = witnesses[seed]
                with np.load(path, allow_pickle=False) as old:
                    captured = tape["actuators_rad"][frame : frame + 320]
                    if not np.array_equal(captured, old["native_actions"]):
                        bad.append({"seed": seed, "reason": "archived_window_actuator_mismatch"})
                        continue
            name = Path("tapes") / f"{seed}.npz"
            _save(args.run / name, tape)
            records[seed] = {"trial": trial, "tape": str(name), "tape_sha256": digest(args.run / name),
                             "first_rgb_sha256": images}
    if bad:
        write_json(args.run / "capture-quarantine.json", bad)
        raise RuntimeError(f"{len(bad)} fixed archived successes did not reproduce exactly")
    write_json(args.run / "capture.json", {
        "split": "train", "source_manifests_sha256": ARCHIVE_SHA, "observers": observers,
        "protected_manifests_sha256": protected, "episodes": [records[seed] for seed in ORDER],
    })


def create_dataset(root):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    joints = {"dtype": "float32", "shape": (6,), "names": list(JOINTS)}
    image = {"dtype": "video", "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
             "names": ["height", "width", "channels"]}
    return LeRobotDataset.create(
        repo_id="local/diamond-native-self-imitation", root=root, fps=FPS, robot_type="so101",
        features={STATE: joints.copy(), "action": joints.copy(), **{key: image.copy() for key in CAMERA_KEYS}},
        use_videos=True, image_writer_threads=2, encoder_threads=1, video_backend="pyav",
        rgb_encoder=RGBEncoderConfig(vcodec="h264", pix_fmt="yuv444p", g=12, crf=15,
                                     preset="veryfast", extra_options={"bf": 0}),
        streaming_encoding=False, batch_encoding_size=1, video_files_size_in_mb=32,
    )


def render_episode(sim, dataset, entry, tape, witness):
    row = entry["trial"]
    sim.reset(row["seed"], row["group"], domain=row["domain"])
    if sim.layout.arm_profile != row["arm_profile"] or tape["state_spec"].item() != int(STATE_SPEC):
        raise ValueError("Replay profile or integration format changed")
    if not np.array_equal(_integration(sim), tape["initial"]):
        raise ValueError("The recorded integration start differs from reset identity")
    _restore(sim, SimpleNamespace(integration=tape["initial"], goal_hold=tape["initial_hold"].item()))
    control = tape["actuators_rad"]
    labels = control.astype(np.float32)
    joints = tape["joint_samples_rad"]
    if control.shape != (row["steps"], 6) or joints.shape != (row["steps"] + 1, 6):
        raise ValueError("Recorded actuator and joint frame counts disagree with strict outcome")
    if not np.array_equal(np.clip(labels, sim.limits[:, 0], sim.limits[:, 1]), control):
        raise ValueError("The float32 actuator labels do not reproduce the issued controls")
    receipts, pixels, goal_hold = {}, {}, 0
    for i, action in enumerate(labels):
        if not np.array_equal(sim.state, joints[i]):
            raise ValueError(f"Measured servo state drifted at tick {i}")
        if witness is not None:
            at, snapshot, terminal = witness
            if i == at:
                with np.load(snapshot, allow_pickle=False) as prior:
                    if not np.array_equal(_integration(sim), prior["state"]):
                        raise ValueError("Archived window starts at different integration state")
            if i == at + 320:
                with np.load(terminal, allow_pickle=False) as prior:
                    if not np.array_equal(_integration(sim), prior["native_terminal"]):
                        raise ValueError("Archived window ends at different integration state")
                receipts = {"window_start_tick": at, "window_ticks": 320,
                            "snapshot_sha256": digest(snapshot), "witness_sha256": digest(terminal)}
        observation = sim.observe()
        if i == 0:
            if raw_images(observation) != entry["first_rgb_sha256"]:
                raise ValueError("Rendered reset RGB differs from the capture")
            pixels = {key: observation[key].copy() for key in CAMERA_KEYS}
        dataset.add_frame({**observation, "action": action, "task": TASK})
        complete = sim.step(action)
        goal_hold = goal_hold + 1 if sim.goal_reached() else 0
        if complete != (i + 1 == len(labels)):
            raise ValueError(f"The replay terminated at a different tick {i + 1}")
    if (
        goal_hold != HOLD_STEPS or sim._hold != tape["terminal_hold"].item()
        or not np.array_equal(sim.state, joints[-1])
        or not np.array_equal(_integration(sim), tape["terminal"])
        or any(row[key] != value for key, value in sim.goal_pose_metrics().items())
        or (witness is not None and not receipts)
    ):
        raise ValueError("Exact replay or strict terminal alignment changed")
    return receipts, pixels


def verify_video(root, published, pixels, run):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    reader = LeRobotDataset("local/diamond-native-self-imitation", root=root,
                            video_backend="torchcodec", return_uint8=True)
    if len(reader) != sum(row["steps"] for row in published) or reader.num_episodes != len(ORDER):
        raise ValueError("Dataset episode or action-frame counts differ from the verified tapes")
    index, errors = 0, []
    for episode, row in enumerate(published):
        item = reader[index]
        if (item["episode_index"].item(), item["index"].item()) != (episode, index):
            raise ValueError("LeRobot episode or frame IDs differ from the verified order")
        with np.load(run / row["tape"], allow_pickle=False) as tape:
            for i in (0, row["steps"] - 1):
                sample = reader[index + i]
                if (not np.array_equal(sample[STATE].numpy(), tape["joint_samples_rad"][i])
                    or not np.array_equal(sample["action"].numpy(), tape["actuators_rad"][i].astype(np.float32))):
                    raise ValueError("Decoded q/action frames differ from the verified tape")
        for key in CAMERA_KEYS:
            decoded = item[key].numpy().transpose(1, 2, 0)
            if decoded.dtype != np.uint8 or decoded.shape != pixels[episode][key].shape:
                raise ValueError("Decoded H.264 view has the wrong shape or dtype")
            errors.append(float(np.abs(decoded.astype(np.float32) - pixels[episode][key]).mean()))
        index += row["steps"]
    if max(errors) > 6.0:
        raise ValueError("Encoded sensor frames differ too much from exact raw replay")
    return {"decoded_rgb_views": len(errors), "max_rgb_mae": max(errors)}


def render(args):
    expected, witnesses, _, _ = cohort(args)
    capture_path = args.run / "capture.json"
    capture = json.loads(capture_path.read_text())
    entries = capture["episodes"]
    if capture["split"] != "train" or tuple(entry["trial"]["seed"] for entry in entries) != ORDER:
        raise ValueError("Capture receipt does not match the exact ordered train cohort")
    partial = args.run / ".dataset.partial"
    final = args.run / "dataset"
    if partial.exists() or final.exists():
        raise ValueError("Use a fresh dataset destination")
    disk_guard(args.run)
    dataset = create_dataset(partial)
    published, pixels = [], []
    with DiamondSim() as sim:
        for entry in entries:
            seed = entry["trial"]["seed"]
            disk_guard(args.run)
            tape_path = args.run / entry["tape"]
            if digest(tape_path) != entry["tape_sha256"] or entry["trial"] != {
                k: v for k, v in expected[seed].items() if k != "selector_capture"
            }:
                raise ValueError(f"Unverified raw trial or tape hash at seed {seed}")
            try:
                with np.load(tape_path, allow_pickle=False) as raw:
                    receipt, frame = render_episode(sim, dataset, entry, dict(raw), witnesses.get(seed))
                dataset.save_episode()
            except Exception as error:
                write_json(args.run / "render-quarantine.json", {"seed": seed, "reason": str(error)})
                raise
            pixels.append(frame)
            published.append({**entry["trial"], "tape": entry["tape"], "tape_sha256": entry["tape_sha256"],
                              "strict_hold_ticks": HOLD_STEPS, "archived_window": receipt})
            print(f"Verified and encoded native episode {seed} ({entry['trial']['steps']} frames)", flush=True)
    dataset.finalize()
    video = verify_video(partial, published, pixels, args.run)
    report = {"verified": True, "split": "train", "official_score_eligible": False,
              "trajectories": len(published), "frames": sum(row["steps"] for row in published),
              "archived_exact_windows": sum(bool(row["archived_window"]) for row in published),
              "capture_sha256": digest(capture_path), "source_manifests_sha256": ARCHIVE_SHA,
              "dataset": str(final), "episodes": published, **video}
    write_json(partial / "generation.json", report)
    partial.rename(final)
    write_json(args.run / "training-seeds.json", list(ORDER))
    write_json(args.run / "verification.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "render"))
    for name in ("run", "archive", "bundle"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--protected-seeds", type=Path, action="append", required=True)
    args = parser.parse_args()
    (capture if args.mode == "capture" else render)(args)


if __name__ == "__main__":
    main()
