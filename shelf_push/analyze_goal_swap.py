"""Verify matched goal-swap rollouts and compute layout-paired estimates."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .goal_swap import OBJECTIVES, ROOT, deserialize
from .collect_retrieval import OBJECTS, scene, object_poses
from .mpc import blocked
from .retrieval import RetrievalTask


METHODS = (*OBJECTIVES, "geometric", "full_state", "opposite_command")
BUDGET = 115.


def change(blue, orange):
    if blue["kind"] != orange["kind"]:
        return "different primitive"
    return "identical command" if blue == orange else "same primitive, different parameters"


def check(rows):
    methods = {(r["method"], r["goal"]): r for r in rows}
    assert len(methods) == len(rows)
    assert len({r["initial_digest"] for r in rows}) == 1
    assert len({r["reference_digest"] for r in rows}) == 2
    for goal, donor in zip(OBJECTS, reversed(OBJECTS)):
        assert len({r["reference_digest"] for r in rows if r["goal"] == goal}) == 1
        root = methods["retrieval",goal]["first_menu"]
        donor_command = methods["retrieval",donor]["first"]
        assert methods["opposite_command",goal]["first"] == donor_command
        for objective in OBJECTIVES:
            r = methods[objective,goal]
            fields = ("kind", "params", "known_goal", "utilities")
            assert [[p[k] for k in fields] for p in r["first_menu"]] == [[p[k] for k in fields] for p in root]
            if root:
                winner = max(r["first_menu"], key=lambda p: p["score"])
                assert r["first"] == {"kind": winner["kind"], "params": winner["params"]}
        eligible = [p for p in root if p["kind"] == donor_command["kind"]]
        should_run = bool(eligible) and donor_command["kind"] != methods["retrieval",goal]["first"]["kind"]
        assert (("opposite_primitive",goal) in methods) == should_run
        if should_run:
            best = max(eligible, key=lambda p: p["score"])
            assert methods["opposite_primitive",goal]["first"] == {"kind": best["kind"], "params": best["params"]}
    for r in rows:
        assert len(r["steps"]) <= 6 and r["success"] == (r["status"] == "retrieved")
        travel = sum((np.array(s["motion_mm"]) for s in r["steps"]), start=np.zeros(2))
        np.testing.assert_allclose(r["travel_mm"], travel)
        np.testing.assert_allclose(r["other_mm"], travel[1-OBJECTS.index(r["goal"])])
    return methods


def outcomes(rows):
    return dict(n=len(rows), successes=sum(r["success"] for r in rows),
                within_limit=sum(r["success"] and r["other_mm"] <= BUDGET for r in rows),
                mean_other_mm=np.mean([r["other_mm"] for r in rows]),
                median_other_mm=np.median([r["other_mm"] for r in rows]),
                mean_actions=np.mean([len(r["steps"]) for r in rows]),
                wrong_objects=sum(r["status"] == "wrong_object" for r in rows),
                mean_camera_endpoint_mm=np.mean([r["camera_endpoint_travel_mm"] for r in rows]),
                mean_step_planning_ms=np.mean([s["planning_ms"] for r in rows for s in r["steps"]]))


def estimate(numer, denom, draws):
    """Ratio of sums. Both goals of a shelf move together, including for eligible-only subsets."""
    numer, denom = np.array(numer), np.array(denom)
    if denom.sum() == 0:
        return None
    counts = denom[draws].sum(axis=1)
    samples = numer[draws].sum(axis=1)[counts > 0]/counts[counts > 0]
    return dict(n=int(denom.sum()), estimate=float(numer.sum()/denom.sum()),
                ci95=np.quantile(samples,[.025,.975]).tolist())


def analyze(directory):
    rows = [json.loads(line) for line in (directory/"trials.jsonl").read_text().splitlines()]
    seeds = sorted({r["seed"] for r in rows})
    idx = {seed: check([r for r in rows if r["seed"] == seed]) for seed in seeds}
    families = np.array([idx[s]["retrieval",OBJECTS[0]]["family"] for s in seeds])
    rng = np.random.default_rng(1707)
    draws = np.column_stack([rng.choice(np.flatnonzero(families == f), (10000,sum(families == f)))
                             for f in sorted(set(families))])
    pairs = []
    for seed in seeds:
        pair = idx[seed]
        blue, orange = [pair["retrieval",g] for g in OBJECTS]
        family, sizes, xy = scene(seed)
        # Ground truth for stratifying the results only. Reconstruct the initial physical scene.
        task = RetrievalTask(half_sizes=sizes)
        task.reset(seed=seed, goal=OBJECTS[1], layout_xy=xy)
        centers = object_poses(task)[:,:3]
        p = dict(seed=seed, family=family, change=change(blue["first"], orange["first"]),
                 cube_pixels=orange["initial_pixels"][OBJECTS[1]],
                 cube_corridor_blocked=bool(blocked(centers[1],centers[0],sizes[OBJECTS[0]][0])))
        for prefix, r in (("blue",blue),("orange",orange)):
            swapped = pair["opposite_command",r["goal"]]
            p.update({prefix+"_first": r["first"]["kind"], prefix+"_command": json.dumps(r["first"]["params"]),
                      prefix+"_success": r["success"], prefix+"_other_mm": r["other_mm"],
                      prefix+"_swapped_success": swapped["success"], prefix+"_swapped_other_mm": swapped["other_mm"]})
        pairs.append(p)
    with (directory/"pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pairs[0].keys())
        writer.writeheader()
        writer.writerows(pairs)
    rates = {}
    for method in METHODS:
        rates[method] = {g: outcomes([idx[s][method,g] for s in seeds]) for g in OBJECTS}
        rates[method]["all"] = outcomes([idx[s][method,g] for s in seeds for g in OBJECTS])
        changes = [change(*(idx[s][method,g]["first"] for g in OBJECTS)) for s in seeds]
        rates[method]["first_changes"] = dict(Counter(changes))

    def contrasts(other, category=None):
        totals = {key: [] for key in ("success","other_mm","within_limit")}
        denoms = []
        for seed, p in zip(seeds,pairs):
            matched = [(idx[seed]["retrieval",g],idx[seed][other,g]) for g in OBJECTS
                       if (other,g) in idx[seed] and (category is None or p["change"] == category)]
            denoms.append(len(matched))
            for key in totals:
                def value(r):
                    return int(r["success"] and r["other_mm"] <= BUDGET) if key == "within_limit" else r[key]
                totals[key].append(sum(value(a)-value(b) for a,b in matched))
        return {k: estimate(v,denoms,draws) for k,v in totals.items()}

    changes = [int(p["change"] == "different primitive") for p in pairs]
    report = dict(layouts=len(seeds), episodes=len(rows), joint_disturbance_limit_mm=BUDGET,
                  primitive_switch_rate=estimate(changes,[1]*len(seeds),draws),
                  action_pairs=dict(Counter(p["blue_first"]+" / "+p["orange_first"] for p in pairs)),
                  by_method=rates,
                  retrieval_minus_control={m: contrasts(m) for m in (*METHODS[1:], "opposite_primitive")},
                  exact_swap_by_change={k: contrasts("opposite_command", k) for k in sorted({p["change"] for p in pairs})})
    goal_delta = {}
    for key in ("success","other_mm"):
        goal_delta[key] = estimate([p["orange_"+key]-p["blue_"+key] for p in pairs], [1]*len(pairs), draws)
    report["orange_minus_blue_on_same_shelf"] = goal_delta
    groups = {f: [p for p in pairs if p["family"] == f] for f in sorted(set(families))}
    groups.update({label: [p for p in pairs if predicate(p)] for label,predicate in (
        ("cube_below_12_pixels",lambda p:p["cube_pixels"] < 12),
        ("cube_visible_blocked",lambda p:p["cube_pixels"] >= 12 and p["cube_corridor_blocked"]),
        ("cube_visible_clear",lambda p:p["cube_pixels"] >= 12 and not p["cube_corridor_blocked"]))})
    report["strata"] = {k: dict(layouts=len(v), changes=sum(p["change"]=="different primitive" for p in v),
                                 pairs=dict(Counter(p["blue_first"]+" / "+p["orange_first"] for p in v))) for k,v in groups.items()}
    report["when_first_moves_differ"] = {}
    for category in sorted({p["change"] for p in pairs}):
        selected = [idx[p["seed"]] for p in pairs if p["change"] == category]
        report["when_first_moves_differ"][category] = {
            method: {g: outcomes([s[method,g] for s in selected]) for g in OBJECTS}
            for method in ("retrieval","opposite_command")}
    eligible = [r for r in rows if r["method"] == "opposite_primitive"]
    report["primitive_intervention"] = {}
    for goal in OBJECTS:
        group = [r for r in eligible if r["goal"] == goal]
        report["primitive_intervention"][goal] = dict(
            eligible=len(group), native=outcomes([idx[r["seed"]]["retrieval",goal] for r in group]) if group else None,
            forced=outcomes(group) if group else None)
    report["paired_retrieval_outcomes"] = dict(Counter(
        ("box yes" if p["blue_success"] else "box no")+" / "+("cube yes" if p["orange_success"] else "cube no")
        for p in pairs))
    native = [r for r in rows if r["method"] == "retrieval"]
    worst = max(native,key=lambda r:r["other_mm"])
    _, sizes, xy = scene(worst["seed"])
    task = RetrievalTask(half_sizes=sizes)
    task.reset(seed=worst["seed"], goal=worst["goal"], layout_xy=xy)
    xyz = [object_poses(task)[:, :3].tolist()]
    for step in worst["steps"]:
        _, _, _, info = task.step(deserialize(step))
        assert info["status"] == step["status"]
        xyz.append(object_poses(task)[:, :3].tolist())
    np.testing.assert_allclose(1000*np.linalg.norm(np.diff(xyz,axis=0),axis=2).sum(axis=0),worst["travel_mm"])
    report["largest_native_disturbance"] = dict(seed=worst["seed"], goal=worst["goal"],
        other_mm=worst["other_mm"], xyz_m_by_step=xyz, status=worst["status"],
        mean_other_mm_omitting_entire_layout=np.mean([r["other_mm"] for r in native if r["seed"]!=worst["seed"]])
        if len(seeds)>1 else None)
    (directory/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return rows, pairs, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT/"results/goal_swap_v1")
    directory = parser.parse_args().directory
    _, _, report = analyze(directory)
    print(report["action_pairs"], report["primitive_switch_rate"])
