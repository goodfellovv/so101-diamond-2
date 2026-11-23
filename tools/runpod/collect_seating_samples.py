"""Render balanced, physically settled procedural samples for the seating observer."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from so101_diamond.expert import STAGING_XY_TOLERANCE, STAGING_Z_TOLERANCE
from so101_diamond.held_placement_eval import _cube_contacts
from so101_diamond.placement_routing import STAGING_CENTERS
from so101_diamond.scene import CAMERAS, CUBE_COUNT, GOAL_YAW, HALF_CUBE, JOINTS
from so101_diamond.seating_observer import PATCH_SHAPE, SeatingCrop
from so101_diamond.sim import (
    ANGLE_TOLERANCE,
    FACE_ROTATIONS,
    HOLD_STEPS,
    PLACEMENT_DOMAINS,
    DiamondSim,
)
from so101_diamond.staged_slots import PRESENT_HEIGHT_M, PRESENT_XY_M

STRATA = (
    "good",
    "xy_inside",
    "xy_outside",
    "yaw_inside",
    "yaw_outside",
    "wrong_quadrant",
    "side",
    "down",
    "empty",
)
SHAPES = {
    "rgb": (np.uint8, PATCH_SHAPE),
    "q": (np.float32, (len(JOINTS),)),
    "slot": (np.int8, ()),
    "seed": (np.int64, ()),
    "arm_seed": (np.int64, ()),
    "split": (np.int8, ()),
    "delta_xyz_m": (np.float32, (3,)),
    "yaw_cos_sin": (np.float32, (2,)),
    "present": (np.int8, ()),
    "blue_up": (np.int8, ()),
    "visible": (np.int8, ()),
    "strict": (np.int8, ()),
    "stratum": (np.int8, ()),
    "domain": (np.int8, ()),
    "arm_profile": (np.int8, ()),
    "clear": (np.int8, ()),
    "geometry_error_rad": (np.float32, ()),
    "visible_pixels": (np.int16, (len(CAMERAS),)),
}
SEED_BANDS = ((11_000_000, 21_000_000), (12_000_000, 22_000_000))
ATTEMPTS = 32
WARMUP_TICKS = 8
BLUE_UP_MIN = 0.96
CORNERS = HALF_CUBE * np.array(list(product((-1, 1), repeat=3)))


def _schedule(index):
    block, stratum = divmod(index, len(STRATA))
    placement, slot = divmod(block, CUBE_COUNT)
    parity, domain = divmod(placement, len(PLACEMENT_DOMAINS))
    return stratum, slot, domain, parity % 2


def _pose(rng, stratum, slot):
    limits = (
        (0, 5, 0, 8),
        (5.5, 6.8, 0, 4),
        (7.2, 11, 0, 4),
        (0, 3, 9, 11.6),
        (0, 3, 12.4, 19),
        (0, 5, 0, 8),
        (0, 8, 0, 180),
        (0, 8, 0, 180),
    )
    low, high, yaw_low, yaw_high = limits[stratum]
    azimuth = rng.uniform(-np.pi, np.pi)
    xy = STAGING_CENTERS[slot] + rng.uniform(low, high) * 1e-3 * np.array(
        (np.cos(azimuth), np.sin(azimuth))
    )
    yaw = rng.uniform(yaw_low, yaw_high) * rng.choice((-1, 1))
    if STRATA[stratum] == "wrong_quadrant":
        yaw += rng.choice((-90, 90, 180))
    face = int(rng.integers(2, 6)) if STRATA[stratum] == "side" else int(STRATA[stratum] == "down")
    rotation = Rotation.from_rotvec([0, 0, GOAL_YAW[slot] + np.deg2rad(yaw)])
    return np.r_[xy, HALF_CUBE + 0.0005], rotation * FACE_ROTATIONS[face], face


def _scene(sim, seed, arm_seed, slot, stratum, domain, parity):
    domain = PLACEMENT_DOMAINS[domain]
    sim.reset(arm_seed, "blue_up", domain=domain)
    expected = ("nominal", "expanded")[parity]
    if sim.layout.arm_profile != expected or sim._arm_in_contact():
        return None, None
    arm = sim.state.copy()
    sim.reset(seed, "mixed", domain=domain)
    base = sim.layout
    rng = np.random.default_rng(seed)
    positions, rotations, faces = base.positions.copy(), base.rotations.as_quat(), base.faces.copy()
    cube = None
    shuffled = rng.permutation(CUBE_COUNT).tolist()
    if STRATA[stratum] != "empty":
        cube = shuffled.pop()
        position, rotation, face = _pose(rng, stratum, slot)
        positions[cube], rotations[cube], faces[cube] = position, rotation.as_quat(), face
    neighbors = [other for other in range(CUBE_COUNT) if other != slot]
    count = int(rng.integers(3))
    for i, other in zip(shuffled[:count], rng.permutation(neighbors)[:count], strict=True):
        position, rotation, face = _pose(rng, 0, other)
        positions[i], rotations[i], faces[i] = position, rotation.as_quat(), face
    layout = replace(
        base,
        arm=arm,
        arm_profile=expected,
        positions=positions,
        rotations=Rotation.from_quat(rotations),
        faces=faces,
    )
    return layout, cube


def _truth(sim, cube, slot):
    positions = sim.cube_positions
    offset = positions - np.r_[STAGING_CENTERS[slot], HALF_CUBE]
    near = np.flatnonzero(
        (np.linalg.norm(offset[:, :2], axis=1) <= PRESENT_XY_M)
        & (np.abs(offset[:, 2]) <= PRESENT_HEIGHT_M)
    ).tolist()
    if cube is None:
        if near:
            return None
        return dict(
            present=0,
            blue_up=-1,
            strict=0,
            delta_xyz_m=np.zeros(3),
            yaw_cos_sin=np.zeros(2),
            geometry_error_rad=0.0,
        )
    if near != [cube]:
        return None
    orientation = sim.cube_rotations[cube]
    matrix = orientation.as_matrix()
    blue_up = bool(matrix[2, 2] >= BLUE_UP_MIN)
    yaw = np.arctan2(matrix[1, 0], matrix[0, 0]) - GOAL_YAW[slot]
    angle = (sim.goal_rotations[slot].inv() * orientation).magnitude()
    strict = (
        np.linalg.norm(offset[cube, :2]) <= STAGING_XY_TOLERANCE
        and abs(offset[cube, 2]) <= STAGING_Z_TOLERANCE
        and angle <= 1.5 * ANGLE_TOLERANCE
    )
    return dict(
        present=1,
        blue_up=int(blue_up),
        strict=int(strict),
        delta_xyz_m=offset[cube],
        yaw_cos_sin=np.array([np.cos(yaw), np.sin(yaw)]) if blue_up else np.zeros(2),
        geometry_error_rad=angle,
    )


def _settled_sample(sim, layout, cube, slot):
    sim.set_layout(layout, settle_steps=0)
    dofs = np.array([joint.dofadr[0] for joint in sim.cube_joints])[:, None] + np.arange(6)
    strict = True
    result = None
    for tick in range(WARMUP_TICKS + HOLD_STEPS):
        supported, touched = _cube_contacts(sim)
        if set(sim.cubes) & touched or sim._arm_in_contact():
            return None, "contact"
        if tick >= WARMUP_TICKS:
            velocities = sim.data.qvel[dofs]
            if (
                not set(sim.cubes) <= supported
                or (np.linalg.norm(velocities[:, :3], axis=1) > 0.01).any()
                or (np.linalg.norm(velocities[:, 3:], axis=1) > 0.25).any()
                or (np.abs(sim.cube_positions[:, 2] - HALF_CUBE) > STAGING_Z_TOLERANCE).any()
            ):
                return None, "not_settled_and_supported"
            result = _truth(sim, cube, slot)
            if result is None:
                return None, "slot_identity_or_presence"
            strict &= bool(result["strict"])
        if tick + 1 < WARMUP_TICKS + HOLD_STEPS:
            mujoco.mj_step(sim.model, sim.data, nstep=sim.substeps)
            mujoco.mj_forward(sim.model, sim.data)
    result["strict"] = int(strict)
    return result, None


def _matches_stratum(label, stratum):
    if stratum == 8:
        return label["present"] == 0
    if label["present"] != 1 or label["blue_up"] != int(stratum < 6):
        return False
    if stratum == 2:
        return np.linalg.norm(label["delta_xyz_m"][:2]) > STAGING_XY_TOLERANCE
    if stratum in (4, 5):
        return label["geometry_error_rad"] > 1.5 * ANGLE_TOLERANCE
    return label["strict"] == int(stratum in (0, 1, 3))


def _visibility(sim, cube, crop, device):
    if cube is None:
        return -1, np.zeros(len(CAMERAS), dtype=np.int16)
    renderer = sim.renderer
    pixels = []
    renderer.enable_segmentation_rendering()
    try:
        for camera in CAMERAS:
            renderer.update_scene(sim.data, camera=camera, scene_option=sim.render_options)
            segmentation = renderer.render()
            ids = segmentation[..., 0]
            geom = (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
            pixels.append(np.count_nonzero(sim.model.geom_bodyid[ids[geom]] == sim.cubes[cube]))
    finally:
        renderer.disable_segmentation_rendering()
    world = sim.cube_rotations[cube].apply(CORNERS) + sim.cube_positions[cube]
    projection, _ = crop.pixels(
        torch.tensor(world, dtype=torch.float32, device=device)[None, None],
        (sim.image_size, sim.image_size),
    )
    footprint = [ConvexHull(view).volume for view in projection[0, :, 0].cpu().numpy()]
    fraction = max(np.asarray(pixels) / np.maximum(footprint, 1))
    # Partial silhouettes between these bounds remain unlabelled.
    return (1 if fraction >= 0.65 else 0 if fraction <= 0.25 else -1), pixels


@torch.inference_mode()
def collect(args):
    sizes = (args.train_samples, args.validation_samples)
    arrays = {key: np.empty((sum(sizes), *shape), dtype) for key, (dtype, shape) in SHAPES.items()}
    crop = SeatingCrop().to(args.device)
    rejections, coverage = Counter(), Counter()
    index = 0
    with DiamondSim() as sim:
        for split, count in enumerate(sizes):
            scene_band, arm_band = SEED_BANDS[split]
            for i in range(count):
                stratum, slot, domain, parity = _schedule(i + args.seed_offset)
                for attempt in range(ATTEMPTS):
                    token = (args.seed_offset + i) * ATTEMPTS + attempt
                    seed, arm_seed = scene_band + token, arm_band + 2 * token + parity
                    try:
                        layout, cube = _scene(sim, seed, arm_seed, slot, stratum, domain, parity)
                    except RuntimeError:
                        rejections["unsafe_native_reset"] += 1
                        continue
                    if layout is None:
                        rejections["unsafe_arm_profile"] += 1
                        continue
                    labels, reason = _settled_sample(sim, layout, cube, slot)
                    if reason is not None:
                        rejections[reason] += 1
                        continue
                    if not _matches_stratum(labels, stratum):
                        rejections["outside_requested_geometry"] += 1
                        continue
                    observation = sim.observe()
                    views = np.stack(
                        [observation[f"observation.images.{view}"] for view in CAMERAS]
                    )
                    rgb = torch.from_numpy(views).permute(0, 3, 1, 2)[None].to(args.device)
                    cropped = crop(rgb, torch.tensor([slot], device=args.device))[0].cpu().numpy()
                    visible, pixels = (
                        _visibility(sim, cube, crop, args.device)
                        if args.segmentation
                        else (-1, np.full(len(CAMERAS), -1, dtype=np.int16))
                    )
                    q = observation["observation.state"]
                    clear = bool(q[-1] >= 0.28 and sim.data.site("pinch").xpos[2] >= 0.055)
                    sample = dict(
                        rgb=cropped,
                        q=q,
                        slot=slot,
                        seed=seed,
                        arm_seed=arm_seed,
                        split=split,
                        stratum=stratum,
                        domain=domain,
                        arm_profile=parity,
                        clear=int(clear),
                        visible=visible,
                        visible_pixels=pixels,
                        **labels,
                    )
                    for key, value in sample.items():
                        arrays[key][index] = value
                    coverage[f"{split}/{PLACEMENT_DOMAINS[domain]}/{STRATA[stratum]}"] += 1
                    index += 1
                    break
                else:
                    raise RuntimeError(
                        f"Exhausted {ATTEMPTS} layout/arm attempts for split {split}, row {i}, "
                        f"slot {slot}, {STRATA[stratum]}: {dict(rejections)}"
                    )
                if index % 144 == 0:
                    print(f"{index}/{sum(sizes)} settled scenes", flush=True)
    return arrays, dict(
        samples_by_split=sizes,
        strata=STRATA,
        domains=PLACEMENT_DOMAINS,
        arm_profiles=("nominal", "expanded"),
        layout_and_arm_seed_bands=SEED_BANDS,
        seed_offset=args.seed_offset,
        attempts_per_sample=ATTEMPTS,
        warmup_ticks=WARMUP_TICKS,
        settle_ticks=HOLD_STEPS,
        segmentation=args.segmentation,
        observer_inputs=("rgb", "q", "slot"),
        coverage=coverage,
        rejections=rejections,
        known_visible_counts=dict(Counter(arrays["visible"].tolist())),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-samples", type=int, default=1152)
    parser.add_argument("--validation-samples", type=int, default=288)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--segmentation", action="store_true", help="label offline visibility")
    args = parser.parse_args()
    report = args.output.with_suffix(".json")
    largest = max(args.train_samples, args.validation_samples)
    if (
        min(args.train_samples, args.validation_samples) < 1
        or args.train_samples + args.validation_samples > 16384
        or not 0 <= args.seed_offset < args.seed_offset + largest <= 1_000_000 // (2 * ATTEMPTS)
    ):
        parser.error("Use positive split counts within memory and disjoint seed bands")
    if args.output.suffix != ".npz" or args.output.exists() or report.exists():
        parser.error("Choose new .npz and .json outputs")
    arrays, metadata = collect(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
        path = Path(stream.name)
        try:
            np.savez(stream, **arrays)
            stream.close()
            path.replace(args.output)
        finally:
            path.unlink(missing_ok=True)
    report.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
