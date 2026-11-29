"""Team Stephen's children: one submission, several policies, chosen per task by task_id (RULES.md: "You may
branch on task_id"). A = rcpolicy (survey perception + scripted IK skills, current), A6 = rcpolicy6 (the same
policy as submitted in #6, perception v2 from /weights/perception_v2), A9 = rcpolicy9 (the policy as submitted in
#9, perception v3 from /weights/perception), B = policy.geo_ik_policy (GeoIK + dual
vision + Qwen3-4B ordering). The platform scores are deterministic per task, so each task id goes to the policy
that scored best on it. B3 = policy3 (zidong's GeoIK v3, weights from /weights/b3). B6, B7, B8 = policy6,
policy7, policy8 (later GeoIK versions; perception and order weights from /weights/b3, which holds the same files
as ZIDONG25/CAP-v4; language model from /weights/lang_llm, shared with B)."""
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

# task_id -> "A", "A6", "A9", "A12", "A13", "A14", "B", "B3", "B6", "B7" or "B8"; anything not listed goes to DEFAULT. All listed policies load at start.
ROUTE = {"bolt_to_tray": "B6", "bolt_and_nut_to_fixture": "B6", "1": "B6", "2": "A", "3": "B", "4": "A"}
DEFAULT = "B6"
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


def _lang_hook(llm):
    """A's second reading of the instruction (rcpolicy/langcheck.py): B's language model on A's survey.
    (instruction, [(name, class, pose word, position, axis)], fixture pose) -> [(part, seat, on, pose)]."""
    import numpy as np
    from policy.scene import FixturePose, PartEst, SceneEst

    def hook(instruction, spec, fixture):
        parts = {n: PartEst(n, pid, pose, np.asarray(pos, float), np.asarray(ax, float)) for n, pid, pose, pos, ax in spec}
        scene = SceneEst(FixturePose(*fixture), parts, [])
        return [(g.part, g.seat, g.on, g.pose) for g in llm.select_and_order_goals(instruction, scene, None)]
    return hook


def _share_language_model() -> None:
    """B, B6, B7 and B8 read the same language model files with the same settings. Load them once and give
    every policy the same model (it is only ever read), so memory does not grow with the number of policies."""
    try:
        from transformers import AutoModelForCausalLM
    except Exception:  # noqa: BLE001
        return
    load, loaded = AutoModelForCausalLM.from_pretrained, {}

    def from_pretrained(path, *args, **kw):
        key = (os.path.realpath(str(path)), repr(args), repr(sorted(kw.items())))
        if key not in loaded:
            loaded[key] = load(path, *args, **kw)
        return loaded[key]

    AutoModelForCausalLM.from_pretrained = staticmethod(from_pretrained)


def _last_gripper(out: dict, before: float) -> float:
    try:
        if out.get("type") == "action_chunk":
            return float(out["actions"][-1]["gripper"])
        return float(out["gripper"])
    except Exception:  # noqa: BLE001
        return before


class RouterPolicy(Policy):
    def load(self) -> None:
        _limit_threads()
        need = set(ROUTE.values()) | {DEFAULT}
        self.p = {}
        import importlib
        for name, pkg in (("A", "rcpolicy"), ("A6", "rcpolicy6"), ("A9", "rcpolicy9"), ("A12", "rcpolicy12"),
                          ("A13", "rcpolicy13"), ("A14", "rcpolicy14")):
            if name in need:  # only the packages a route names are in the submission
                self.p[name] = importlib.import_module(pkg + ".policy").RCPolicy()
                self.p[name].load()
        _share_language_model()
        for name, pkg in (("B", "policy"), ("B3", "policy3"), ("B6", "policy6"), ("B7", "policy7"), ("B8", "policy8")):
            if name in need:
                self.p[name] = importlib.import_module(pkg + ".geo_ik_policy").GeoIKPolicy()
                self.p[name].load()
        _limit_threads()
        llm = getattr(getattr(self.p.get("B"), "orderer", None), "llm", None)
        if llm is not None and os.environ.get("RC_LANG_CHECK", "1") != "0":
            for name in ("A", "A12", "A13", "A14"):  # the versions that take a second reading of the instruction
                if name in self.p:
                    self.p[name].lang_hook = _lang_hook(llm)
        print(f"[router] loaded {sorted(self.p)}; route {ROUTE}, default {DEFAULT}; "
              f"A language check {'on' if getattr(self.p.get('A'), 'lang_hook', None) else 'off'}", flush=True)

    def act(self, obs: dict) -> dict:
        tid = str(obs.get("task_id") or "")
        which = ROUTE.get(tid, DEFAULT)
        ep = obs.get("episode_id")
        if ep != getattr(self, "_grip_ep", None):
            self._grip_ep, self._grip = ep, 1.0  # a repetition starts with the gripper open
        try:
            out = self.p[which].act(obs)
        except BaseException as exc:  # noqa: BLE001 - never let anything end the repetition
            print(f"[router] {which} act failed on task {tid}: {exc!r}\n{traceback.format_exc()[-600:]}", flush=True)
            return {"type": "joint_delta", "values": [0.0] * 6, "gripper": self._grip}  # stand still, keep the grip
        self._grip = _last_gripper(out, self._grip)
        if tid and not tid.isdigit():  # public tasks only: the platform publishes this output to the team
            try:
                self._diag(tid, which, obs)
            except Exception:  # noqa: BLE001 - notes must never cost a step
                pass
        return out

    def _say(self, st: dict, text: str) -> None:
        if st["lines"] < 30:  # the platform keeps the last 150 lines of a task's four repetitions
            st["lines"] += 1
            print(text[:420], flush=True)

    def _diag(self, tid: str, which: str, obs: dict) -> None:
        """What the policy saw and decided, in a few lines per repetition (public tasks)."""
        import math
        st = self.__dict__.setdefault("_dg", {"ep": None, "n": 0, "plog": 0, "xlog": 0, "world": False, "lines": 0})
        ep = obs.get("episode_id")
        if ep != st["ep"]:
            st.update(ep=ep, n=st["n"] + 1, plog=0, xlog=0, world=False, lines=0)
            rgb = ""
            try:
                import base64
                import io
                import numpy as np
                from PIL import Image
                im = np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["images"]["wrist"]))).convert("RGB"))
                rgb = f" wrist mean rgb {[int(v) for v in im.reshape(-1, 3).mean(0)]} std {int(im.std())}"
            except Exception:  # noqa: BLE001
                pass
            self._say(st, f"[diag] rep {st['n']} {tid} via {which} from step {obs.get('step')}: {obs.get('instruction')!r}{rgb}")
        e = getattr(self.p[which], "_episode", None)
        if e is None:
            return
        prov = getattr(e, "provider", None)
        if prov is not None:
            w = getattr(prov, "cache", None)
            if w is not None and not st["world"]:
                st["world"] = True
                parts = "; ".join(f"{p.part_id} ({p.pos[0]:.3f},{p.pos[1]:.3f}) tilt {math.degrees(p.tilt):.0f}" for p in w.parts.values())
                self._say(st, f"[diag] fixture ({w.fixture[0]:.3f},{w.fixture[1]:.3f},{math.degrees(w.fixture[2]):.1f} deg); parts: {parts}")
                self._say(st, f"[diag] goals {[(g.part, g.seat, g.on, g.pose) for g in w.goals]} ordered {w.ordered}")
            log = getattr(prov, "log", [])
            for line in log[st["plog"]:]:
                self._say(st, f"[diag] {line}")
            st["plog"] = len(log)
        ex = getattr(e, "ex", None)
        if ex is not None:
            log = getattr(ex, "log", [])
            new = log[st["xlog"]:]
            st["xlog"] = len(log)
            if new:
                self._say(st, f"[diag] step {obs.get('step')}: " + " ".join(
                    str(x[2]) if len(x) == 3 and x[1] == "call" else str(x) for x in new))
