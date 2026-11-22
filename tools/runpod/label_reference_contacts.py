"""Replay full-reset videos and label the state before each recorded action.

Contact bits are fixed pad, moving pad, table and any robot link.
Confirmed cube indices use -1 for absent. Geometry errors are indexed by
cube then slot. A confirmed grasp provides position in metres and two
directed rotation axes in the pinch frame.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from append_corrections import correction_source
from prepare_data import episode_stops

from so101_diamond.expert import STAGING_XY_TOLERANCE, STAGING_Z_TOLERANCE, Expert
from so101_diamond.joint_history import _read_dataset
from so101_diamond.macro_labels import _recorded_actions, _save
from so101_diamond.recovery import FULL_REFERENCE_OUTCOME, STATE_SPEC, _integration
from so101_diamond.scene import CAMERAS, CUBE_COUNT, HALF_CUBE, JOINTS
from so101_diamond.sim import ANGLE_TOLERANCE, DiamondSim

FIXED_PAD, MOVING_PAD, TABLE, ROBOT = 1, 2, 4, 8
PADS = FIXED_PAD | MOVING_PAD
CONFIRM_TICKS = 3


class ContactLabels:
    def __init__(self, sim: DiamondSim):
        self.sim = sim
        model = sim.model
        self.table = model.geom("table").id
        self.pads = {model.geom("fixed_pad").id: FIXED_PAD, model.geom("moving_pad").id: MOVING_PAD}
        self.cubes = {body: idx for idx, body in enumerate(sim.cubes)}
        self.robot_root = model.body("base").id
        self.velocity = np.array([int(joint.dofadr[0]) for joint in sim.cube_joints])
        self.pinch = sim.data.site("pinch")
        self.staging_xy = np.stack([Expert._staging_xy(slot) for slot in range(CUBE_COUNT)])
        self.goal_frames = sim.goal_rotations.as_matrix()

    def contacts(self) -> np.ndarray:
        bits = np.zeros(CUBE_COUNT, dtype=np.uint8)
        model = self.sim.model
        for contact in self.sim.data.contact:
            for cube_geom, other_geom in (
                (contact.geom1, contact.geom2),
                (contact.geom2, contact.geom1),
            ):
                cube = self.cubes.get(model.geom_bodyid[cube_geom])
                if cube is not None:
                    if other_geom == self.table:
                        bits[cube] |= TABLE
                    elif model.body_rootid[model.geom_bodyid[other_geom]] == self.robot_root:
                        bits[cube] |= ROBOT | self.pads.get(other_geom, 0)
        return bits

    def replay(self, states, actions, start, arrays) -> None:
        grasp_ticks = np.zeros(CUBE_COUNT, dtype=np.int32)
        staged_ticks = np.zeros((CUBE_COUNT, CUBE_COUNT), dtype=np.int32)
        for tick, (state, action) in enumerate(zip(states, actions, strict=True), start):
            if not np.array_equal(state, self.sim.state):
                raise ValueError(f"Recorded joint positions differ from replay at row {tick}")
            contacts = self.contacts()
            centers = self.sim.cube_positions
            rotations = self.sim.cube_rotations.as_matrix()
            xy = np.linalg.norm(centers[:, None, :2] - self.staging_xy, axis=-1)
            height = np.abs(centers[:, 2] - HALF_CUBE)
            trace = np.einsum("cij,sij->cs", rotations, self.goal_frames)
            angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))

            velocity = self.sim.data.qvel[self.velocity[:, None] + np.arange(6)]
            settled = (
                ((contacts & (ROBOT | TABLE)) == TABLE)
                & (np.linalg.norm(velocity[:, :3], axis=1) <= 0.01)
                & (np.linalg.norm(velocity[:, 3:], axis=1) <= 0.25)
                & (height <= STAGING_Z_TOLERANCE)
            )
            staged = settled[:, None] & (xy <= STAGING_XY_TOLERANCE)
            staged &= angle <= 1.5 * ANGLE_TOLERANCE
            staged_ticks = (staged_ticks + 1) * staged
            confirmed = staged_ticks >= CONFIRM_TICKS
            arrays["staged_cube"][tick] = np.where(
                confirmed.any(axis=0), confirmed.argmax(axis=0), -1
            )

            grasp_ticks = (grasp_ticks + 1) * ((contacts & PADS) == PADS)
            grasped = np.flatnonzero(grasp_ticks >= CONFIRM_TICKS)
            if len(grasped) == 1:
                (cube,) = grasped
                arrays["grasped_cube"][tick] = cube
                inverse = self.pinch.xmat.reshape(3, 3).T
                relative = inverse @ rotations[cube]
                arrays["grasped_pose_in_pinch"][tick] = np.r_[
                    inverse @ (centers[cube] - self.pinch.xpos), relative[:, :2].T.ravel()
                ]
            arrays["contact_bits"][tick] = contacts
            arrays["staging_xy_error_m"][tick] = xy
            arrays["cube_height_error_m"][tick] = height
            arrays["staging_rotation_error_rad"][tick] = angle
            self.sim.step(action)


def label(roots: list[Path], output: Path) -> None:
    sources = [correction_source(root) for root in roots]
    if len(set().union(*(seeds for _, seeds in sources))) != sum(
        len(seeds) for _, seeds in sources
    ):
        raise ValueError("Reference sources repeat training seeds")
    frames = sum(source.frames for source, _ in sources)
    cubes = (frames, CUBE_COUNT)
    pairs = (*cubes, CUBE_COUNT)
    arrays = {
        "contact_bits": np.empty(cubes, dtype=np.uint8),
        "staged_cube": np.full(cubes, -1, dtype=np.int8),
        "grasped_cube": np.full(frames, -1, dtype=np.int8),
        "grasped_pose_in_pinch": np.zeros((frames, 9), dtype=np.float32),
        "staging_xy_error_m": np.empty(pairs, dtype=np.float32),
        "cube_height_error_m": np.empty(cubes, dtype=np.float32),
        "staging_rotation_error_rad": np.empty(pairs, dtype=np.float32),
    }
    seeds, stops, offset = [], [], 0
    with DiamondSim() as sim:
        labels = ContactLabels(sim)
        for root, (source, _) in zip(roots, sources, strict=True):
            manifest = json.loads((root / "generation.json").read_text())
            features = json.loads((root / "meta/info.json").read_text())["features"]
            if manifest["outcome"] != FULL_REFERENCE_OUTCOME or any(
                features[f"observation.images.{camera}"]["dtype"] != "video" for camera in CAMERAS
            ):
                raise ValueError(f"Expected a verified full-reset video source: {root}")
            ends = episode_stops(root, source.episodes, source.frames)
            states, _ = _read_dataset(root)
            actions = _recorded_actions(root, ends)
            if states.shape != (source.frames, len(JOINTS)):
                raise ValueError(f"Invalid recorded joint positions in {root}")
            for row, start, stop in zip(
                manifest["episodes"], np.r_[0, ends[:-1]], ends, strict=True
            ):
                seed = row["seed"]
                sim.reset(seed, row["group"], domain=row["domain"])
                with np.load(root / row["snapshot"], allow_pickle=False) as saved:
                    if (
                        saved["state_spec"].item() != int(STATE_SPEC)
                        or saved["goal_hold"].item() != 0
                        or not np.array_equal(saved["state"], _integration(sim))
                    ):
                        raise ValueError(f"Initial state differs from snapshot for seed {seed}")
                labels.replay(states[start:stop], actions[start:stop], offset + start, arrays)
                if not sim.succeeded:
                    raise ValueError(f"Verification replay failed to assemble seed {seed}")
                seeds.append(seed)
                stops.append(offset + stop)
            offset += source.frames
            print(f"Verified {offset}/{frames} rows across {len(seeds)} episodes", flush=True)

    _save(output, dict(**arrays, episode_seed=seeds, episode_stop=stops))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new frame-aligned NPZ file")
    parser.add_argument(
        "roots", type=Path, nargs="+", help="raw video roots in dataset merge order"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    label(args.roots, args.output)


if __name__ == "__main__":
    main()
