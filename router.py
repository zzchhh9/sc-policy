"""Team Stephen's children: one submission, several policies, chosen per task by task_id (RULES.md: "You may
branch on task_id"). A = rcpolicy (survey perception + scripted IK skills, current), A6 = rcpolicy6 (the same
policy as submitted in #6, perception v2 from /weights/perception_v2), A9 = rcpolicy9 (the policy as submitted in
#9, perception v3 from /weights/perception), B = policy.geo_ik_policy (GeoIK + dual
vision + Qwen3-4B ordering). The platform scores are deterministic per task, so each task id goes to the policy
that scored best on it."""
from __future__ import annotations

import os

# The container has 8 CPUs; thread pools sized from the host's core count can run into the 1024-process limit.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faulthandler  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

faulthandler.enable(file=sys.stderr, all_threads=True)  # a native crash prints its stack to the policy log

try:
    from rc_sdk.policy import Policy
except ImportError:  # local tools without the SDK
    class Policy:  # type: ignore[no-redef]
        pass

# task_id -> "A", "A6", "A9" or "B"; anything not listed goes to DEFAULT. All listed policies load at start.
ROUTE = {"bolt_to_tray": "A6", "bolt_and_nut_to_fixture": "A6", "1": "A6", "2": "A9", "3": "B", "4": "A6"}
DEFAULT = "A"
_OVERRIDE = os.environ.get("RC_ROUTE", "")  # local tests only, e.g. "bolt_to_tray=B,3=A"
for _kv in filter(None, _OVERRIDE.split(",")):
    ROUTE[_kv.split("=")[0]] = _kv.split("=")[1]


def _limit_threads() -> None:
    try:
        import torch
        torch.set_num_threads(8)
    except Exception:  # noqa: BLE001
        pass
    try:
        import cv2
        cv2.setNumThreads(2)
    except Exception:  # noqa: BLE001
        pass
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(8)
    except Exception:  # noqa: BLE001
        pass


class RouterPolicy(Policy):
    def load(self) -> None:
        _limit_threads()
        need = set(ROUTE.values()) | {DEFAULT}
        self.p = {}
        if "A" in need:
            from rcpolicy.policy import RCPolicy
            self.p["A"] = RCPolicy()
            self.p["A"].load()
        if "A6" in need:
            from rcpolicy6.policy import RCPolicy as RCPolicy6
            self.p["A6"] = RCPolicy6()
            self.p["A6"].load()
        if "A9" in need:
            from rcpolicy9.policy import RCPolicy as RCPolicy9
            self.p["A9"] = RCPolicy9()
            self.p["A9"].load()
        if "B" in need:
            from policy.geo_ik_policy import GeoIKPolicy
            self.p["B"] = GeoIKPolicy()
            self.p["B"].load()
        _limit_threads()
        print(f"[router] loaded {sorted(self.p)}; route {ROUTE}, default {DEFAULT}", flush=True)

    def act(self, obs: dict) -> dict:
        tid = str(obs.get("task_id") or "")
        which = ROUTE.get(tid, DEFAULT)
        try:
            return self.p[which].act(obs)
        except BaseException as exc:  # noqa: BLE001 - never let anything end the repetition
            print(f"[router] {which} act failed on task {tid}: {exc!r}\n{traceback.format_exc()[-600:]}", flush=True)
            return {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
