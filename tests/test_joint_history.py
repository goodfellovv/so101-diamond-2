from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np

from so101_diamond import learning
from so101_diamond.joint_history import HISTORY_AGES, JOINT_HISTORY, JointHistory, _past_states

STATE = "observation.state"


def test_indexed_and_runtime_history_match_across_episodes():
    episodes = np.repeat(np.arange(3), [8, 20, 5])
    states = np.arange(len(episodes) * 6, dtype=np.float32).reshape(-1, 6)
    indexed = _past_states(states, episodes)
    history = JointHistory()
    for i, state in enumerate(states):
        if i == 0 or episodes[i - 1] != episodes[i]:
            history.reset(state)
        else:
            history.advance(state)
        np.testing.assert_array_equal(history.observation(), indexed[i])


class _Sim:
    image_size = 64
    steps_by_seed = {1: 5, 2: 19, 3: 11, 4: 13}

    def __init__(self, model=None):
        self.model = model

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def reset(self, seed, group, *, domain="grid"):
        self.seed = seed
        self.steps = 0
        self.layout = SimpleNamespace(domain=domain, arm_profile="test")

    @property
    def state(self):
        return np.full(6, self.seed * 100 + self.steps, dtype=np.float32)

    def observe(self, **_):
        return {STATE: self.state}

    def step(self, _):
        self.steps += 1
        return self.steps == self.steps_by_seed[self.seed]

    def goal_pose_metrics(self):
        return {}


def _assert_history(state, history):
    seed, frame = divmod(int(state[0]), 100)
    expected = [np.full(6, seed * 100 + max(0, frame - age)) for age in HISTORY_AGES]
    np.testing.assert_array_equal(history, expected)


def test_single_evaluation_tracks_every_servo_frame(monkeypatch):
    def load_policy(checkpoint, device, *, joint_history):
        def act(observation):
            step = int(observation[STATE][0]) % 100
            if act.calls % 4 == 0:
                assert step == act.calls
                _assert_history(observation[STATE], joint_history.observation())
            act.calls += 1
            return np.zeros(6)

        def reset():
            act.calls = 0

        return act, reset, 4

    monkeypatch.setattr(learning, "DiamondSim", _Sim)
    monkeypatch.setattr(learning, "load_policy", load_policy)
    reports = list(learning._evaluate_single("unused", "cpu", [(1, "any"), (2, "any")], 20, "grid"))
    assert [report["steps"] for report in reports] == [5, 19]


def test_batch_history_clears_when_slots_refill_asynchronously(monkeypatch):
    def load_batch_policy(checkpoint, device, slots):
        def predict(observations, active_slots):
            for observation in observations:
                _assert_history(observation[STATE], observation[JOINT_HISTORY])
            return np.zeros((len(active_slots), 4, 6))

        return predict, lambda _: None, True

    monkeypatch.setattr(learning, "DiamondSim", _Sim)
    monkeypatch.setattr(learning, "_load_batch_policy", load_batch_policy)
    monkeypatch.setattr(learning.mujoco, "Renderer", lambda *_: nullcontext())
    requests = [(seed, "any") for seed in _Sim.steps_by_seed]
    reports = list(learning._evaluate_batch("unused", "cpu", requests, 20, 2, "continuous"))
    assert {report["seed"]: report["steps"] for report in reports} == _Sim.steps_by_seed
