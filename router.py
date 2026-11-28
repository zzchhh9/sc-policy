"""Team Stephen's children: one submission, two policies, chosen per task by task_id (RULES.md: "You may
branch on task_id"). A = rcpolicy (survey perception + scripted IK skills), B = policy.geo_ik_policy
(GeoIK + dual vision + Qwen3-4B ordering). Each task id goes to the policy that scored higher on it."""
from __future__ import annotations

import traceback

try:
    from rc_sdk.policy import Policy
except ImportError:  # local tools without the SDK
    class Policy:  # type: ignore[no-redef]
        pass

# task_id -> "A" or "B"; anything not listed goes to DEFAULT. Both load at start: in one process B costs ~0.2 GiB
# more with A beside it (shared CUDA context), so the peak stays near B's own.
ROUTE = {"3": "B"}
DEFAULT = "A"
_OVERRIDE = __import__("os").environ.get("RC_ROUTE", "")  # local tests only, e.g. "bolt_to_tray=B,3=A"
for _kv in filter(None, _OVERRIDE.split(",")):
    ROUTE[_kv.split("=")[0]] = _kv.split("=")[1]


class RouterPolicy(Policy):
    def load(self) -> None:
        from policy.geo_ik_policy import GeoIKPolicy
        from rcpolicy.policy import RCPolicy
        self.a = RCPolicy()
        self.a.load()
        self.b = GeoIKPolicy()
        self.b.load()
        print(f"[router] loaded A (rcpolicy) and B (geo_ik); route {ROUTE}", flush=True)

    def act(self, obs: dict) -> dict:
        tid = str(obs.get("task_id") or "")
        which = ROUTE.get(tid, DEFAULT)
        try:
            return (self.b if which == "B" else self.a).act(obs)
        except Exception as exc:  # noqa: BLE001 - never let an exception end the repetition
            print(f"[router] {which} act failed on task {tid}: {exc!r}\n{traceback.format_exc()[-600:]}", flush=True)
            return {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
