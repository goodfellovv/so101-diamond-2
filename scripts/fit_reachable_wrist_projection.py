"""Fit a high/open SO-101 wrist residual from synthetic static kinematics."""

import argparse
import csv
import json
import tempfile
from dataclasses import replace
from hashlib import file_digest, sha256
from itertools import zip_longest
from pathlib import Path

import mujoco
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F

from so101_diamond.cube_labels import POSITION_ORIGIN_M, POSITION_SCALE_M
from so101_diamond.motion import CartesianLine, MotionController, MotionFailure, PoseMove
from so101_diamond.pinch_kinematics import PinchKinematics
from so101_diamond.scene import JOINTS, make_scene
from so101_diamond.sim import FPS, HOME

TRAIN_SEEDS = (741031, 741257, 741517, 741769)
HELD_SEEDS = (742037, 742521)
WIDTH = 96
MAX_TRAIN_BRANCH_RAD = 1.10
MAX_FRAME_DELTA_DEG = 22.0
POSITION_TOLERANCE_M = 0.28 / 120
ANGLE_STEPS = (0, 3, 6, 10, 14, 18, 22)
FEATURES = "ordered measured q6/rad + native pinch xyz/m + world frame columns x,y"
SCHEMA = "so101-high-open-wrist-so3-residual-v2"
WORKSPACE_X = (0.08, 0.40)
WORKSPACE_Y_ABS = 0.22
WORKSPACE_Z = (0.05, 0.205)
OPEN_JAW = 0.28
PROFILE = "synthetic_high_open_direct_world_so3_residual"


def robot_model():
    xml, assets = make_scene()
    return mujoco.MjModel.from_xml_string(xml, assets)


def axis6(frame):
    return frame[..., :, :2].transpose(-1, -2).flatten(-2)


def frame_angle(a, b):
    cosine = ((a * b).sum(dim=(-1, -2)) - 1) * 0.5
    return cosine.clamp(-1, 1).acos().rad2deg()


def basis_from_axis6(axes):
    x, y = axes.unflatten(-1, (2, 3)).unbind(-2)
    x = F.normalize(x, dim=-1)
    y = F.normalize(y - (x * y).sum(dim=-1, keepdim=True) * x, dim=-1)
    return torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1)


def rotation_from_vector(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).unflatten(-1, (3, 3))
    theta = (vector.square().sum(dim=-1) + 1e-12).sqrt()[..., None, None]
    first = torch.sinc(theta / np.pi)
    second = 0.5 * torch.sinc(theta / (2 * np.pi)).square()
    identity = torch.eye(3, dtype=vector.dtype, device=vector.device)
    return identity + first * skew + second * (skew @ skew)


class WristProjection(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.fk = PinchKinematics()
        limits = np.stack([model.actuator(name).ctrlrange for name in JOINTS])
        self.register_buffer("limits", torch.tensor(limits, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "origin", torch.tensor(POSITION_ORIGIN_M, dtype=torch.float32), persistent=False
        )
        self.head = nn.Sequential(
            nn.Linear(15, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 3)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, measured_q, requested_xyz, requested_axis6):
        if (
            measured_q.shape[-1:] != (6,)
            or requested_xyz.shape[-1:] != (3,)
            or requested_axis6.shape[-1:] != (6,)
            or measured_q.shape[:-1] != requested_xyz.shape[:-1]
            or measured_q.shape[:-1] != requested_axis6.shape[:-1]
        ):
            raise ValueError("Expected measured q6, XYZ and 6D frame axes with matching batches")
        low, high = self.limits.T
        q_scaled = 2 * (measured_q - low) / (high - low) - 1
        xyz = (requested_xyz - self.origin) / POSITION_SCALE_M
        raw = self.head(torch.cat((q_scaled, xyz, requested_axis6), dim=-1))
        norm = (raw.square().sum(dim=-1, keepdim=True) + 1e-12).sqrt()
        vector = np.deg2rad(MAX_FRAME_DELTA_DEG) * raw * (norm.tanh() / norm)
        return rotation_from_vector(vector) @ basis_from_axis6(requested_axis6)

    def geometry_sha256(self):
        digest = sha256()
        for name, item in sorted(self.named_buffers()):
            value = item.detach().cpu().contiguous().numpy()
            digest.update(f"{name}:{value.dtype.str}:{value.shape}\n".encode())
            digest.update(value.tobytes())
        return digest.hexdigest()


def axis_normal(fk, joints, frame):
    eps = 0.001
    delta = eps * torch.eye(5)
    p_plus, r_plus = fk(joints[:, None] + delta)
    p_minus, r_minus = fk(joints[:, None] - delta)
    xyz_jacobian = ((p_plus - p_minus) / (2 * eps)).transpose(1, 2)
    dr = (r_plus - r_minus) @ frame[:, None].transpose(-1, -2) / (2 * eps)
    omega = (
        torch.stack(
            (
                dr[:, :, 2, 1] - dr[:, :, 1, 2],
                dr[:, :, 0, 2] - dr[:, :, 2, 0],
                dr[:, :, 1, 0] - dr[:, :, 0, 1],
            ),
            dim=1,
        )
        * 0.5
    )
    _, singular, basis = torch.linalg.svd(xyz_jacobian, full_matrices=True)
    tangent = omega @ basis[:, 3:].transpose(1, 2)
    normal = torch.linalg.cross(tangent[..., 0], tangent[..., 1])
    rank_valid = (singular[:, -1] > 0.008) & (normal.norm(dim=1) > 0.08)
    return F.normalize(normal, dim=1), rank_valid


def in_workspace(xyz):
    return (
        (xyz[:, 0] >= WORKSPACE_X[0])
        & (xyz[:, 0] <= WORKSPACE_X[1])
        & (xyz[:, 1].abs() <= WORKSPACE_Y_ABS)
        & (xyz[:, 2] >= WORKSPACE_Z[0])
        & (xyz[:, 2] <= WORKSPACE_Z[1])
    )


@torch.inference_mode()
def synthetic_group(head, seed, count):
    generator = torch.Generator().manual_seed(seed)
    low, high = (x.cpu() for x in head.limits.T)
    home = torch.tensor(HOME[:5], dtype=torch.float32)
    parts = []
    for _ in range(32):
        n = max(128, count)
        kind = (torch.randint(5, (n,), generator=generator) == 0).long()
        global_q = low[:5] + (high[:5] - low[:5]) * torch.rand((n, 5), generator=generator)
        nearby_q = home + torch.randn((n, 5), generator=generator) * 0.55
        goal = torch.where((torch.arange(n) % 2 == 0)[:, None], global_q, nearby_q)
        goal = goal.clamp(low[:5] + 0.025, high[:5] - 0.025)
        radii = torch.tensor((0.30, 0.65, MAX_TRAIN_BRANCH_RAD - 0.06))
        radius = torch.where(kind == 1, 0.12, radii[torch.arange(n) % 3])[:, None]
        direction = 2 * torch.rand((n, 5), generator=generator) - 1
        direction /= direction.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
        scale = 0.55 + 0.45 * torch.rand((n, 1), generator=generator)
        initial = (goal + radius * scale * direction).clamp(low[:5], high[:5])
        xyz, achieved = head.fk(goal)
        from_xyz, _ = head.fk(initial)
        travel = (xyz - from_xyz).norm(dim=1)
        maximum_travel = torch.where(kind == 1, 0.10, 0.19)
        eligible = in_workspace(xyz) & in_workspace(from_xyz) & (travel >= 0.002)
        eligible &= travel <= maximum_travel
        if not eligible.any():
            continue
        goal, initial, xyz, achieved, from_xyz, kind = (
            array[eligible] for array in (goal, initial, xyz, achieved, from_xyz, kind)
        )
        # Synthetic line targets retain a local unobstructed joint branch in the kinematic sense.
        t = torch.linspace(0, 1, 5)[None, :, None]
        path_p, path_r = head.fk(initial[:, None] + t * (goal - initial)[:, None])
        chord = from_xyz[:, None] + t * (xyz - from_xyz)[:, None]
        line_fit = ((path_p - chord).norm(dim=-1).amax(dim=1) <= POSITION_TOLERANCE_M * 0.6) & (
            frame_angle(path_r, achieved[:, None]).amax(dim=1) <= 10.0
        )
        normal, rank_valid = axis_normal(head.fk, goal, achieved)
        valid = rank_valid & ((kind == 0) | line_fit)
        if not valid.any():
            continue
        goal, initial, xyz, achieved, normal, kind = (
            array[valid] for array in (goal, initial, xyz, achieved, normal, kind)
        )
        m = len(goal)
        choice = torch.randint(len(ANGLE_STEPS), (m,), generator=generator)
        signs = 2 * torch.randint(2, (m,), generator=generator) - 1
        angles = torch.tensor(ANGLE_STEPS)[choice] * signs
        noise = angles[:, None].float().deg2rad() * normal
        if (choice == 1).any():
            # Realizable nearby orientation perturbations distinguish edits from a required noop.
            weak = choice == 1
            near_goal = goal[weak].clone()
            near_goal[:, 4] = (near_goal[:, 4] + angles[weak].float().deg2rad()).clamp(
                low[4], high[4]
            )
            near_p, near_r = head.fk(near_goal)
            same_site = (near_p - xyz[weak]).norm(dim=1) <= POSITION_TOLERANCE_M * 0.2
            use = torch.where(weak)[0][same_site]
            goal[use], achieved[use], xyz[use] = (
                near_goal[same_site],
                near_r[same_site],
                near_p[same_site],
            )
            noise[use] = 0
            angles[use] = 0
        requested = (
            torch.from_numpy(Rotation.from_rotvec(noise.numpy()).as_matrix()).float() @ achieved
        )
        minimum_jaw = max(float(low[-1]), OPEN_JAW)
        jaw = minimum_jaw + (high[-1] - minimum_jaw) * torch.rand((m, 1), generator=generator)
        q = torch.cat((initial, jaw), dim=1)
        parts.append(
            dict(
                measured_q=q,
                xyz=xyz,
                requested=requested,
                reached=achieved,
                branch_delta_rad=(goal - initial).abs().amax(dim=1),
                kind=kind,
                angle_deg=angles,
            )
        )
        if sum(len(p["kind"]) for p in parts) >= count:
            break
    if sum(len(p["kind"]) for p in parts) < count:
        raise RuntimeError(f"Could not generate the synthetic kinematic group {seed}")
    return {key: torch.cat([p[key] for p in parts])[:count].clone() for key in parts[0]}


def _file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save_head(head, path):
    state = {name: value.detach().cpu().contiguous() for name, value in head.state_dict().items()}
    save_file(
        state,
        path,
        metadata=dict(
            schema=SCHEMA,
            projection_profile=PROFILE,
            feature_order=FEATURES,
            geometry_sha256=head.geometry_sha256(),
            kinematic_only="true",
            official_score_eligible="false",
        ),
    )


def load_head(path, model, expected_sha):
    if _file_sha(path) != expected_sha:
        raise ValueError("Kinematic head weight checksum differs")
    loaded = WristProjection(model)
    with safe_open(path, framework="pt", device="cpu") as file:
        meta = file.metadata()
    if meta != dict(
        schema=SCHEMA,
        projection_profile=PROFILE,
        feature_order=FEATURES,
        geometry_sha256=loaded.geometry_sha256(),
        kinematic_only="true",
        official_score_eligible="false",
    ):
        raise ValueError("Kinematic head feature or static geometry provenance differs")
    loaded.load_state_dict(load_file(path), strict=True)
    return loaded.eval()


def loss_terms(frame, batch):
    error = (frame - batch["reached"]).square().mean(dim=(-1, -2)) / 0.02
    clean = batch["angle_deg"] == 0
    return error.mean(), (error * clean).sum() / clean.sum().clamp_min(1)


def native_pass(controller, motion, start, requested_xyz, kind):
    issued = []
    controller.target = start.copy()
    controller.send = lambda q: issued.append(q.copy())
    try:
        controller.execute(motion)
    except MotionFailure:
        return False, len(issued), None
    if not issued:
        return False, 0, None
    if any(action[-1] != np.float32(start[-1]) for action in issued):
        raise RuntimeError("Kinematic diagnostic changed the input jaw")
    endpoint, _, _ = controller.forward_pose(issued[-1])
    xy_error = float(np.linalg.norm(endpoint - requested_xyz))
    if xy_error > POSITION_TOLERANCE_M + 1e-6:
        return False, len(issued), xy_error
    if kind == 1:
        start_pos, _, _ = controller.forward_pose(start)
        displacement = requested_xyz - start_pos
        for command in issued:
            emitted, _, _ = controller.forward_pose(command)
            t = np.clip((emitted - start_pos) @ displacement / (displacement @ displacement), 0, 1)
            if np.linalg.norm(emitted - start_pos - t * displacement) > POSITION_TOLERANCE_M + 1e-6:
                return False, len(issued), xy_error
    return True, len(issued), xy_error


def native_indices(data, ids, limit):
    levels = [
        ids[data["angle_deg"][ids].abs() == degree][:limit].tolist() for degree in ANGLE_STEPS
    ]
    return [index for level in zip_longest(*levels) for index in level if index is not None][:limit]


@torch.inference_mode()
def evaluate(head, model, data, native_limit):
    frame = head(data["measured_q"], data["xyz"], axis6(data["requested"]))
    angle = frame_angle(frame, data["requested"])
    teacher_error = frame_angle(frame, data["reached"])
    original_error = frame_angle(data["requested"], data["reached"])
    accepted = torch.isfinite(angle) & (angle <= MAX_FRAME_DELTA_DEG) & (angle >= 0.01)
    metrics = {}
    for kind, name in enumerate(("pose", "line")):
        ids = torch.where(data["kind"] == kind)[0]
        if not len(ids):
            raise RuntimeError(f"Held synthetic group is missing {name} examples")
        clean = ids[data["angle_deg"][ids] == 0]
        native = []
        endpoint_errors = []
        for index in native_indices(data, ids, native_limit):
            q = data["measured_q"][index].numpy().astype(float)
            position = data["xyz"][index].numpy().astype(float)
            requested = data["requested"][index].numpy().astype(float)
            controller = MotionController(
                model,
                initial=q,
                nominal=HOME,
                frequency=FPS,
                read_pinch=lambda: None,
                send=lambda _: None,
            )
            origin = controller.forward_pose(q)[0]
            controller.read_pinch = origin.copy
            motion = (
                PoseMove(position, requested, q[-1], 4, 1)
                if kind == 0
                else CartesianLine(position, requested, 0.12, 1)
            )
            stock, _, _ = native_pass(controller, motion, q, position, kind)
            projected = replace(motion, frame=frame[index].numpy().astype(float))
            if accepted[index]:
                new, _, endpoint = native_pass(controller, projected, q, position, kind)
                if endpoint is not None:
                    endpoint_errors.append(endpoint * 1000)
            else:
                new = False
            native.append((stock, new, bool(accepted[index])))
        n = sum(admit for _, _, admit in native)
        metrics[name] = dict(
            held=len(ids),
            kinematic_admitted=int(accepted[ids].sum()),
            native_projected_endpoint_mm_p95=float(np.quantile(endpoint_errors, 0.95))
            if endpoint_errors
            else None,
            original_frame_error_deg_median=float(original_error[ids].median()),
            projected_frame_error_deg_median=float(teacher_error[ids].median()),
            orientation_edit_deg_p95=float(angle[ids].quantile(0.95)),
            unchanged_label_orientation_edit_deg_p95=float(angle[clean].quantile(0.95))
            if len(clean)
            else None,
            synthetic_target_branch_delta_rad_p95=float(
                data["branch_delta_rad"][ids].quantile(0.95)
            ),
            native_attempted=len(native),
            native_stock_pass=sum(a for a, _, _ in native),
            native_admitted=n,
            native_projection_pass=sum(b for _, b, _ in native),
            native_gains=sum(not a and b for a, b, _ in native),
            native_regressions=sum(a and not b and use for a, b, use in native),
            native_pass_count_with_abstention=sum(b if use else a for a, b, use in native),
        )
    return metrics


def coverage(data):
    z = data["xyz"][:, 2]
    branch = data["branch_delta_rad"]
    return dict(
        pose=int((data["kind"] == 0).sum()),
        line=int((data["kind"] == 1).sum()),
        target_z_m=[float(z.min()), float(z.max())],
        heights_at_least_150_mm=int((z >= 0.15).sum()),
        branches_at_least_700_mrad=int((branch >= 0.7).sum()),
        max_synthetic_branch_rad=float(branch.max()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-per-seed", type=int, default=6144)
    parser.add_argument("--held-per-seed", type=int, default=1024)
    parser.add_argument("--native-per-kind-and-seed", type=int, default=16)
    args = parser.parse_args()
    if (
        args.output.exists()
        or min(args.steps, args.batch_size, args.train_per_seed, args.held_per_seed) < 1
        or not 0 <= args.native_per_kind_and_seed <= 64
    ):
        parser.error("Use an unused output, positive fit sizes and bounded held native audit")
    torch.set_num_threads(1)
    torch.manual_seed(741001)
    model = robot_model()
    head = WristProjection(model)
    train_parts = [synthetic_group(head, seed, args.train_per_seed) for seed in TRAIN_SEEDS]
    held = {seed: synthetic_group(head, seed, args.held_per_seed) for seed in HELD_SEEDS}
    train = {
        name: torch.cat([group[name] for group in train_parts]).to(args.device)
        for name in train_parts[0]
    }
    head.to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=8e-4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{args.output.name}-", dir=args.output.parent
    ) as temp:
        out = Path(temp)
        with (out / "train-loss.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("step", "train_loss", "frame_loss", "clean_frame_loss"))
            for step in range(1, args.steps + 1):
                ids = torch.randint(len(train["kind"]), (args.batch_size,))
                batch = {k: v[ids] for k, v in train.items()}
                frame = head(batch["measured_q"], batch["xyz"], axis6(batch["requested"]))
                losses = loss_terms(frame, batch)
                loss = losses[0] + 0.50 * losses[1]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                values = [float(x.detach()) for x in (loss, *losses)]
                writer.writerow((step, *values))
                if step == 1 or step % 100 == 0 or step == args.steps:
                    stream.flush()
                    print(f"step={step} train_loss={values[0]:.6f}", flush=True)
        weights = out / "wrist-frame.safetensors"
        original = head.to("cpu").eval()
        save_head(original, weights)
        digest = _file_sha(weights)
        loaded = load_head(weights, model, digest)
        if any(
            not torch.equal(value, loaded.state_dict()[name])
            for name, value in original.state_dict().items()
        ):
            raise RuntimeError("Kinematic head weights failed exact roundtrip")
        summary = dict(
            schema=SCHEMA,
            projection_profile=PROFILE,
            kinematic_only=True,
            official_score_eligible=False,
            features=FEATURES,
            training_data="synthetic_fk_only",
            evaluated_motion_kinds=("PoseMove", "CartesianLine"),
            native_audit="native XYZ/jaw and controller, no contact dynamics or servo execution",
            train_seeds=TRAIN_SEEDS,
            held_seeds=HELD_SEEDS,
            synthetic_scope=dict(
                workspace_x_m=WORKSPACE_X,
                maximum_abs_y_m=WORKSPACE_Y_ABS,
                workspace_z_m=WORKSPACE_Z,
                minimum_jaw_rad=OPEN_JAW,
                maximum_sample_branch_rad=MAX_TRAIN_BRANCH_RAD,
                maximum_travel_m=dict(pose=0.19, line=0.10),
                direction_perturbations_deg=ANGLE_STEPS,
            ),
            trained_per_seed=args.train_per_seed,
            audited_per_seed=args.held_per_seed,
            train_coverage_by_seed={
                str(seed): coverage(data)
                for seed, data in zip(TRAIN_SEEDS, train_parts, strict=True)
            },
            held_coverage_by_seed={str(seed): coverage(data) for seed, data in held.items()},
            geometry_sha256=loaded.geometry_sha256(),
            weights_sha256=digest,
            train_loss_sha256=_file_sha(out / "train-loss.csv"),
            steps=args.steps,
            thresholds=dict(
                position_error_m=POSITION_TOLERANCE_M,
                maximum_orientation_edit_deg=MAX_FRAME_DELTA_DEG,
            ),
            kinematic_metrics_by_held_seed={
                str(seed): evaluate(loaded, model, data, args.native_per_kind_and_seed)
                for seed, data in held.items()
            },
        )
        (out / "receipt.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        out.rename(args.output)


if __name__ == "__main__":
    main()
