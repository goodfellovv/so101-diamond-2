"""Compare late ACT actors by the slot reported by the native RGB entry gate."""

import argparse

from trace_late_assembly_gate import _accepted_entry

from so101_diamond import macro_rollout

ALTERNATE_SLOTS = (0, 1)


def evaluate(args: argparse.Namespace) -> None:
    native_route = macro_rollout.LateAssemblyRouting
    native_handoff = macro_rollout._predict_assembly_handoff
    native_predict = macro_rollout._predict_specialist
    alternate = macro_rollout._load_act(args.alternate_late_assembly_checkpoint, args.device)[:2]
    current_late_actor = None
    validated = False

    class SlotLateAssemblyRouting(native_route):
        def __init__(self):
            super().__init__()
            self.choices = []
            self.use_alternate = False

        def can_enter(self, step, poses, pinch, jaw):
            accepted = super().can_enter(step, poses, pinch, jaw)
            if accepted:
                choice = _accepted_entry(step, poses, pinch, jaw)
                self.use_alternate = choice["vacant_slot"] in ALTERNATE_SLOTS
                choice["actor"] = "alternate" if self.use_alternate else "original"
                choice["checkpoint"] = (
                    args.alternate_late_assembly_checkpoint
                    if self.use_alternate
                    else args.late_assembly_checkpoint
                )
                self.choices.append(choice)
            return accepted

        def report(self, step):
            result = super().report(step)
            result["late_assembly_actor_choices"] = self.choices
            return result

    def handoff(rollout, observations, primary, *positional, **options):
        nonlocal current_late_actor, validated
        late_actor = options.get("late_assembly")
        if late_actor is not None and not validated:
            macro_rollout._validate_staged_policy(primary[0], alternate[0], label="alternate late")
            if args.late_assembly_motions_per_query > alternate[0].config.chunk_size:
                raise ValueError("Late assembly cadence exceeds the alternate actor's chunk size")
            validated = True
        current_late_actor = late_actor
        try:
            return native_handoff(rollout, observations, primary, *positional, **options)
        finally:
            current_late_actor = None

    def predict(rollout, observations, specialist, count, *, commands=None):
        route = rollout.late_assembly_routing
        if (
            specialist is current_late_actor
            and route is not None
            and route.started_at is not None
            and route.use_alternate
        ):
            return native_predict(rollout, observations, alternate, count)
        return native_predict(rollout, observations, specialist, count, commands=commands)

    macro_rollout.LateAssemblyRouting = SlotLateAssemblyRouting
    macro_rollout._predict_assembly_handoff = handoff
    macro_rollout._predict_specialist = predict
    try:
        macro_rollout.run_cli(args)
    finally:
        macro_rollout.LateAssemblyRouting = native_route
        macro_rollout._predict_assembly_handoff = native_handoff
        macro_rollout._predict_specialist = native_predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    macro_rollout.add_cli_arguments(parser)
    parser.add_argument("--alternate-late-assembly-checkpoint", required=True)
    args = parser.parse_args()
    if args.late_assembly_checkpoint is None:
        parser.error("--late-assembly-checkpoint is required")
    evaluate(args)


if __name__ == "__main__":
    main()
