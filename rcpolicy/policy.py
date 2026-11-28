from __future__ import annotations
import base64
import io
import os
import re
import time
from pathlib import Path
from typing import Any
import numpy as np
try:
    from rc_sdk.policy import Policy
except ImportError:

    class Policy:
        pass
from . import langcheck
from .executor import Call, Executor, Path as PathSeg, Servo, Wait
from .instruction import CLUTTER, parse, resolve
from .kin import HOME_Q, MAX_STEP, Kin
from .motion import joint_path
from .skills import Planner
from .world import WorldState
SURVEY_Q = np.array([-3.1041, -1.5928, -1.9655, -1.1624, 1.569, 0.4431])
SURVEY_FAR_Q = np.array([-3.109892, -1.78213, -1.750462, -1.188084, 1.568951, 0.437308])

def decode_image(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    from PIL import Image
    try:
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(value))).convert('RGB'))
    except Exception:
        return None

class ObsView:

    def __init__(self, obs: dict) -> None:
        self.raw = obs
        pro = obs.get('proprio') or {}
        self.joint_pos = np.asarray(pro.get('joint_pos', HOME_Q), float)
        self.joint_vel = np.asarray(pro.get('joint_vel', np.zeros(6)), float)
        self.gripper = float(pro.get('gripper', 1.0))
        self.instruction = str(obs.get('instruction') or '')
        self.task_id = str(obs.get('task_id') or '')
        self._img: dict[str, np.ndarray | None] = {}

    def image(self, name: str, goal: bool=False) -> np.ndarray | None:
        key = ('goal:' if goal else '') + name
        if key not in self._img:
            src = (self.raw.get('goal') if goal else self.raw.get('images')) or {}
            self._img[key] = decode_image(src.get(name))
        return self._img[key]

class VisionProvider:
    live = False

    def __init__(self, perception, kin: Kin, lang=None) -> None:
        self.perception = perception
        self.kin = kin
        self.lang = lang
        self.cache: WorldState | None = None
        self.log: list[str] = []

    def survey(self, obs: ObsView) -> WorldState:
        t0 = time.time()
        img = obs.image('wrist')
        parts, fixture, seats = self._perceive(img, obs.joint_pos)
        parsed = parse(obs.instruction)
        goals = resolve(parsed, parts, seats)
        wanted = sum((1 for g in parsed.goals if not g.sel.every))
        both = re.findall('\\bboth (?:the )?(bolt|screw|nut|washer)s?\\b', obs.instruction.lower())
        for kind in both:
            kind = 'bolt' if kind == 'screw' else kind
            wanted += 2 if sum((1 for p in parts if p.kind == kind and p.part_id not in CLUTTER)) < 2 else 0
        self.missing = len(goals) < wanted or (not goals and bool(parsed.goals))
        low = obs.instruction.lower()
        count_word = re.search('\\b(?:of|from|among|out of) (?:the |these |all )?(two|three|four)\\b', low)
        for g in parsed.goals:
            sel = g.sel
            if not sel.kind or sel.kind == 'any' or (not (sel.extreme or sel.near or sel.far)):
                continue
            need = 3 if sel.extreme == 'middle' else 2
            if count_word:
                need = max(need, {'two': 2, 'three': 3, 'four': 4}[count_word.group(1)])
            seen = sum((1 for p in parts if p.kind == sel.kind and (sel.size or p.part_id not in CLUTTER)))
            if seen < need:
                self.missing = True
        if not goals and hasattr(self.perception, 'parse_goal'):
            try:
                goals = self._goals_from_image(obs.image('wrist', goal=True), parts)
            except Exception as exc:
                self.log.append(f'goal parse failed: {exc!r}')
        ordered = parsed.ordered
        goals, ordered = self._second_opinion(obs, parts, seats, fixture, goals, ordered)
        self.cache = WorldState(parts={p.name: p for p in parts}, seats=seats, goals=goals, ordered=ordered, fixture=tuple((float(v) for v in fixture)))
        self.log.append(f'survey {1000 * (time.time() - t0):.0f} ms, {len(parts)} parts, goals {goals}')
        return self.cache

    def _second_opinion(self, obs: ObsView, parts, seats, fixture, goals: list, ordered: bool) -> tuple[list, bool]:
        if self.lang is None or not seats:
            return (goals, ordered)
        try:
            t0 = time.time()
            by_name = {p.name: p for p in parts}
            raw = self.lang(obs.instruction, langcheck.scene_spec(parts), tuple((float(v) for v in fixture))) or []
            llm = [g for g in langcheck.to_goals(raw) if g.part in by_name and (not g.seat or g.seat in seats) and (not g.on or g.on in by_name)]
            if len(llm) != len(raw):
                llm = []

            def named(gs: list) -> list:
                return sorted(((g.part, g.seat, g.on, g.pose) for g in gs))
            if named(goals) == named(llm):
                if ordered and [g.part for g in llm] != [g.part for g in goals]:
                    self.log.append(f'second opinion: same goals, order from the language model {[g.part for g in llm]}')
                    return (llm, True)
                if not any((g.seat == 'tray' and (not g.pose) and (by_name[g.part].kind == 'bolt') for g in goals)):
                    return (goals, ordered)
            guesses = []
            if hasattr(self.perception, 'parse_goal'):
                try:
                    guesses = self.perception.parse_goal(obs.image('wrist', goal=True))
                    guesses = guesses[0] if isinstance(guesses, tuple) else guesses
                except Exception as exc:
                    self.log.append(f'goal picture failed: {exc!r}')
            chosen, why = langcheck.choose(goals, llm, guesses, by_name)
            self.log.append(f'second opinion {1000 * (time.time() - t0):.0f} ms: rules {goals} | model {llm} | picture {[(g.cls, g.seat, g.on, g.pose) for g in guesses]} -> {why}')
            if why.startswith(('rule', 'agree')):
                return (chosen, ordered)
            return (chosen, True)
        except Exception as exc:
            self.log.append(f'second opinion failed: {exc!r}')
            return (goals, ordered)

    def _perceive(self, img, joint_pos):
        res = self.perception.perceive(img, joint_pos)
        self.last_result = None if isinstance(res, tuple) else res
        if isinstance(res, tuple):
            return res
        fx = getattr(res, 'fixture', None)
        if fx is None:
            fx = getattr(res, 'pose', None)
        return (list(res.parts), tuple(fx) if fx is not None else (0.0, 0.0, 0.0), res.seats)

    def _goals_from_image(self, goal_img, parts) -> list:
        from .world import Goal
        guesses = self.perception.parse_goal(goal_img)
        guesses = guesses[0] if isinstance(guesses, tuple) else guesses
        used, out = (set(), [])
        for gg in guesses:
            cls = getattr(gg, 'part_id', None) or getattr(gg, 'cls', None)
            seat = getattr(gg, 'seat', None)
            cands = [p for p in parts if p.part_id == cls and p.name not in used]
            if cands and seat:
                used.add(cands[0].name)
                out.append(Goal(cands[0].name, seat, '', getattr(gg, 'pose', '') or ''))
        return out

    def far_look(self, obs) -> None:
        img = obs.image('wrist')
        parts, _fixture, _seats = self._perceive(img, obs.joint_pos)
        have = list(self.cache.parts.values())
        added = []
        for i, p in enumerate(parts):
            if any((q.part_id == p.part_id and float(np.linalg.norm(q.pos[:2] - p.pos[:2])) < 0.03 for q in have)):
                continue
            p.name = f'{p.part_id}#f{i}'
            self.cache.parts[p.name] = p
            added.append(p.name)
        parsed = parse(obs.instruction)
        goals = resolve(parsed, list(self.cache.parts.values()), self.cache.seats)
        goals, ordered = self._second_opinion(obs, list(self.cache.parts.values()), self.cache.seats, self.cache.fixture, goals, parsed.ordered)
        if len(goals) >= len(self.cache.goals):
            self.cache.goals = goals
            self.cache.ordered = ordered
        self.used_far = True
        self.log.append(f'far look: added {added}, goals {self.cache.goals}')

    def world(self, obs=None) -> WorldState:
        return self.cache

    def unmet(self, goals: list) -> list:
        res = getattr(self, 'last_result', None)
        if res is None or self.cache is None or getattr(res, 'fixture', None) is None:
            return []
        from .perception import assign_goals
        placed = assign_goals(res.detections, res.fixture)
        seen = {}
        for g in placed:
            seen.setdefault(g.cls, []).append((g.seat or '', g.pose or '', g.on or ''))
        out = []
        for g in goals:
            part = self.cache.parts.get(g.part)
            if part is None:
                continue
            if any((seat == (g.seat or '') and (not g.pose or pose == g.pose) for seat, pose, _on in seen.get(part.part_id, []))):
                continue
            dets = [d for d in res.detections if d.cls == part.part_id]
            if not dets:
                continue
            d = min(dets, key=lambda d: float(np.linalg.norm(d.pos[:2] - part.pos[:2])))
            fresh = self.perception.part_state(d, 0)
            fresh.name = part.name
            self.cache.parts[part.name] = fresh
            out.append(g)
        self.log.append(f'second round: placed {[(g.cls, g.seat, g.pose) for g in placed]}, redo {out}')
        return out

    def resurvey_segments(self, ex) -> list:
        path = joint_path(ex.q_cmd, SURVEY_FAR_Q if getattr(self, 'used_far', False) else SURVEY_Q, kin=self.kin)
        return [PathSeg(path, grip=1.0, label='resurvey'), Servo(tol=0.003, max_steps=10, label='survey_settle'), Wait(1, 'still'), Call(self._refresh, 'reperceive')]

    def _refresh(self, obs, ex) -> list:
        img = obs.image('wrist')
        parts, fixture, seats = self._perceive(img, obs.joint_pos)
        self.log.append('refresh: ' + ', '.join((f'{p.part_id} tilt {np.degrees(p.tilt):.0f} at {np.round(p.pos[:2], 3)}' for p in parts)))
        if self.cache is not None:
            used: set[int] = set()
            lost = []
            for old in list(self.cache.parts.values()):
                cands = [(float(np.linalg.norm(p.pos[:2] - old.pos[:2])), i) for i, p in enumerate(parts) if p.part_id == old.part_id and i not in used]
                cands = [c for c in cands if c[0] < 0.15]
                if not cands:
                    lost.append(old.name)
                    continue
                _, i = min(cands)
                used.add(i)
                parts[i].name = old.name
                self.cache.parts[old.name] = parts[i]
            if lost:
                self.log.append(f'refresh: not seen {lost}')
        return []

class Episode:

    def __init__(self, kin: Kin, provider, recover: bool=False) -> None:
        self.kin = kin
        self.provider = provider
        self.planner = Planner(kin, provider)
        self.planner.recover_ok = recover
        self.ex = Executor(kin=kin)
        if isinstance(provider, VisionProvider):
            path = joint_path(HOME_Q, SURVEY_Q, kin=kin)
            self.ex.push(PathSeg(path, grip=1.0, label='survey'), Servo(tol=0.003, max_steps=10, label='survey_settle'), Wait(1, 'still'), Call(self._survey, 'perceive'), Call(self.planner.start, 'start'))
        else:
            self.ex.push(Call(self.planner.start, 'start'))

    def _survey(self, obs, ex) -> list:
        self.provider.survey(obs)
        if getattr(self.provider, 'missing', False):
            path = joint_path(ex.q_cmd, SURVEY_FAR_Q, kin=self.kin)
            return [PathSeg(path, grip=1.0, label='far_look'), Servo(tol=0.003, max_steps=10, label='far_settle'), Wait(1, 'still'), Call(self._far, 'far_perceive')]
        return []

    def _far(self, obs, ex) -> list:
        self.provider.far_look(obs)
        return []

def to_action(acts: list[tuple[np.ndarray, float]]) -> dict:

    def one(dq, g):
        v = [float(min(MAX_STEP, max(-MAX_STEP, x))) if np.isfinite(x) else 0.0 for x in dq]
        return {'type': 'joint_delta', 'values': v, 'gripper': float(min(1.0, max(0.0, g if np.isfinite(g) else 1.0)))}
    if len(acts) == 1:
        return one(*acts[0])
    return {'type': 'action_chunk', 'actions': [one(dq, g) for dq, g in acts[:16]]}

class RCPolicy(Policy):

    def load(self) -> None:
        self.weights = Path(os.environ.get('RC_WEIGHTS_DIR') or '/weights')
        self.kin = Kin()
        self.perception = None
        pdir = self.weights / 'perception'
        if pdir.is_dir():
            from .perception import SurveyPerception
            self.perception = SurveyPerception(str(pdir))
        else:
            print(f'[rcpolicy] no perception weights in {pdir}; the policy will hold still', flush=True)
        self._ep_id = None
        self._episode: Episode | None = None
        self._memo: tuple | None = None
        if not hasattr(self, 'lang_hook'):
            self.lang_hook = None
        self.kin.ik(HOME_Q, self.kin.fk(SURVEY_Q)[0], self.kin.fk(SURVEY_Q)[1])
        if self.perception is not None:
            try:
                self.perception.perceive(np.zeros((360, 640, 3), np.uint8), SURVEY_Q)
            except Exception as exc:
                print(f'[rcpolicy] perception warm-up failed: {exc!r}', flush=True)
        print('[rcpolicy] loaded', flush=True)

    def act(self, obs: dict) -> dict:
        try:
            return self._act(obs)
        except Exception as exc:
            import traceback
            print(f'[rcpolicy] act failed: {exc!r}\n{traceback.format_exc()[-800:]}', flush=True)
            ep = getattr(self, '_episode', None)
            grip = float(getattr(getattr(ep, 'ex', None), 'grip', 1.0)) if ep is not None else 1.0
            return {'type': 'joint_delta', 'values': [0.0] * 6, 'gripper': min(1.0, max(0.0, grip))}

    def _act(self, obs: dict) -> dict:
        key = (obs.get('episode_id'), int(obs.get('step', 0)))
        if self._memo is not None and self._memo[0] == key:
            return self._memo[1]
        view = ObsView(obs)
        if key[0] != self._ep_id:
            self._ep_id = key[0]
            self._episode = None
            if self.perception is not None:
                from .skills import RECOVER
                recover = RECOVER == 'all' or (RECOVER == 'hidden' and view.task_id in ('1', '2', '3', '4'))
                self._episode = Episode(self.kin, VisionProvider(self.perception, self.kin, getattr(self, 'lang_hook', None)), recover=recover)
        if self._episode is None:
            action = {'type': 'joint_delta', 'values': [0.0] * 6, 'gripper': 1.0}
        else:
            try:
                action = to_action(self._episode.ex.act(view, key[1]))
            except Exception as exc:
                import traceback
                print(f'[rcpolicy] step {key[1]}: {exc!r}\n{traceback.format_exc()[-800:]}', flush=True)
                action = {'type': 'joint_delta', 'values': [0.0] * 6, 'gripper': float(self._episode.ex.grip)}
        self._memo = (key, action)
        return action
