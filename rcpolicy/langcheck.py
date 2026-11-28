from __future__ import annotations
import math
from .instruction import CLUTTER
from .world import Goal

def pose_cat(p) -> str:
    if p.kind == 'bolt':
        if p.tilt < math.radians(20):
            return 'standing'
        return 'leaning' if p.tilt < math.radians(55) else 'lying'
    return 'on_edge' if p.tilt > math.radians(45) else 'lying'

def scene_spec(parts: list) -> list[tuple]:
    return [(p.name, p.part_id, pose_cat(p), [float(v) for v in p.pos], [float(v) for v in p.axis]) for p in parts if p.part_id not in CLUTTER]

def class_key(g, parts: dict) -> tuple:
    p, on = (parts.get(g.part), parts.get(g.on) if g.on else None)
    return (p.part_id if p is not None else '?', g.seat or '', on.part_id if on is not None else '', g.pose or '')

def choose(rule_goals: list, llm_goals: list, guesses: list, parts: dict) -> tuple[list, str]:
    seen: dict[str, list] = {}
    for g in guesses:
        seen.setdefault(g.cls, []).append((g.seat or '', g.pose or ''))

    def cls(name: str) -> str:
        p = parts.get(name)
        return p.part_id if p is not None else '?'

    def sp(g) -> tuple:
        return (g.seat or '', g.pose or '')

    def full(g) -> tuple:
        return (g.part, g.seat or '', g.on or '', g.pose or '')

    def stand(goals: list, why: str) -> tuple[list, str]:
        out, changed = ([], False)
        for g in goals:
            p = parts.get(g.part)
            if p is not None and p.kind == 'bolt' and (g.seat == 'tray') and (not g.pose) and (('tray', 'standing') in seen.get(p.part_id, [])) and (('tray', '') not in seen.get(p.part_id, [])):
                g, changed = (Goal(g.part, g.seat, g.on, 'standing'), True)
            out.append(g)
        return (out, why + ' + standing from the goal picture') if changed else (goals, why)
    if not llm_goals:
        return stand(rule_goals, 'rule')
    if sorted((full(g) for g in rule_goals)) == sorted((full(g) for g in llm_goals)):
        return stand(rule_goals, 'agree')
    R = {g.part: g for g in rule_goals}
    L = {g.part: g for g in llm_goals}

    def from_picture(name: str, v: list, on: str=''):
        if not v or len(v) != 1:
            return None
        seat, pose = v[0]
        kind = getattr(parts.get(name), 'kind', '')
        fits = seat == 'tray' or (seat.startswith('hex') and kind == 'nut') or (seat.startswith('bore') and kind in ('bolt', 'washer'))
        return Goal(name, seat, on, pose if kind == 'bolt' else '') if seat and fits else None
    final, notes = ([], [])
    for name in [g.part for g in llm_goals] + [g.part for g in rule_goals if g.part not in L]:
        r, l, v = (R.get(name), L.get(name), seen.get(cls(name)))
        if r is not None and l is not None:
            if full(r) == full(l):
                pick = r
            elif v and sp(r) in v and (sp(l) not in v):
                pick = r
                notes.append(f'{name}: rules (picture)')
            elif v and sp(l) not in v and (not l.on) and (from_picture(name, v) is not None):
                pick = from_picture(name, v)
                notes.append(f'{name}: picture')
            else:
                pick = l
                notes.append(f'{name}: model' + (' (picture)' if v and sp(l) in v else ''))
        elif l is not None:
            pick = l
            if v and sp(l) not in v and (not l.on) and (from_picture(name, v) is not None):
                pick = from_picture(name, v)
            notes.append(f'{name}: model only')
        else:
            if v and sp(r) in v:
                pick = r
            elif v and (not r.on) and (from_picture(name, v) is not None):
                pick = from_picture(name, v)
            else:
                notes.append(f'{name}: rules only, dropped')
                continue
            notes.append(f'{name}: rules only (picture)')
        final.append(pick)
    if sorted((full(g) for g in final)) == sorted((full(g) for g in rule_goals)):
        return stand(rule_goals, 'rule (' + '; '.join(notes) + ')')
    return stand(final, 'mixed (' + '; '.join(notes) + ')')

def to_goals(raw: list) -> list:
    return [Goal(str(a), str(b or ''), str(c or ''), str(d or '')) for a, b, c, d in raw]
