#!/usr/bin/env python3
"""
Pareto-based Adaptive Kruskal dataset generator.

IMPORTANT:
- Uses warehouse2.py as the simulator/source of truth.
- No fixed weighted J objective is used.
- Coefficient labels come from actual candidate simulations.
- Pareto dominance is based on the measured operational outcomes.
"""

import os
import json
import time
import itertools
import numpy as np
import pandas as pd
import warehouse2 as wh

SEED = 42
N_SCENARIOS = 500
STATES_PER_SCENARIO = 6
CANDIDATES_PER_STATE = 50
MAX_STEPS = 250
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
ALL_OUT = os.path.join(OUTPUT_DIR, "candidate_evaluations_pareto.csv")
STATE_OUT = os.path.join(OUTPUT_DIR, "adaptive_training_dataset_pareto.csv")
INFO_OUT = os.path.join(OUTPUT_DIR, "pareto_dataset_generation_info.json")

ENHANCED = (0.30, 0.15, 0.20, 0.20, 0.05, 0.10)

OBJECTIVES = [
    "distance_m", "energy", "travel_time_s", "mean_congestion",
    "conflicts", "wait_steps", "deadlocks", "turns",
    "local_repairs", "hard_blocked_cells"
]

FEATURES = [
    "scenario_type", "bot_row", "bot_col", "target_row", "target_col",
    "distance_to_target_cells", "distance_to_target_m",
    "moving_robot_count", "cong_scale", "congestion_mean_current",
    "congestion_max_current", "congestion_min_current",
    "route_mean_clearance_current", "route_min_clearance_current"
]

rng = np.random.default_rng(SEED)

def sample_coefficients(n):
    # Dirichlet samples are genuine coefficient configurations on the
    # six-dimensional simplex. Enhanced is inserted separately as baseline.
    return [tuple(x.tolist()) for x in rng.dirichlet(np.ones(6), size=n)]

def make_state(scenario_id, state_id, start, target, mover_shift):
    sim = wh.Sim(silent=True)
    sim.bot = start
    sim.prev_bot = start
    sim.run_start = start
    sim.trail = [start]
    for _ in range(mover_shift):
        for mv in sim.movers:
            mv.advance()

    cong = sim.congestion()
    free_mask = (wh.GRID == 0)
    cong_free = cong[free_mask]
    base_free = wh.BASE_CONGESTION[free_mask]
    route = wh.grid_bfs(start, target)
    clears = [wh.CLEARANCE[c] for c in route] or [0.0]
    dist_cells = abs(start[0]-target[0]) + abs(start[1]-target[1])

    features = {
        "scenario_type": "normal",
        "bot_row": float(start[0]), "bot_col": float(start[1]),
        "target_row": float(target[0]), "target_col": float(target[1]),
        "distance_to_target_cells": float(dist_cells),
        "distance_to_target_m": float(dist_cells * wh.CELL_M),
        "moving_robot_count": float(len(sim.movers)),
        "cong_scale": float(np.clip(cong_free.mean()-base_free.mean(), 0.0, 1.0)),
        "congestion_mean_current": float(cong_free.mean()),
        "congestion_max_current": float(cong_free.max()),
        "congestion_min_current": float(cong_free.min()),
        "route_mean_clearance_current": float(np.mean(clears)),
        "route_min_clearance_current": float(np.min(clears)),
    }
    phases = [mv.i for mv in sim.movers]
    return features, phases

def run_candidate(start, target, phases, coeffs):
    sim = wh.Sim(silent=True)
    sim.bot = start
    sim.prev_bot = start
    sim.run_start = start
    sim.trail = [start]
    for mv, phase in zip(sim.movers, phases):
        mv.i = phase % len(mv.loop)

    sim.set_target_fixed(target, coeffs, "PARETO CANDIDATE")
    while not sim.arrived and sim.step < MAX_STEPS:
        sim.tick()

    m = sim.m
    mean_c = m["cong_sum"] / m["cong_n"] if m["cong_n"] else 0.0
    return {
        "distance_m": float(m["distance_m"]),
        "energy": float(m["energy"]),
        "travel_time_s": float(m["time_s"]),
        "mean_congestion": float(mean_c),
        "conflicts": int(m["conflicts"]),
        "wait_steps": int(m["waits"]),
        "deadlocks": int(m["deadlocks"]),
        "turns": int(m["turns"]),
        "path_switches": int(m["replans"]),
        "local_repairs": int(m["repairs"]),
        "hard_blocked_cells": int(len(sim.blocked)),
        "simulation_steps": int(sim.step),
        "arrived": bool(sim.arrived),
        # W* is diagnostic only; it is NOT used for Pareto selection.
        "reported_wstar": float(m["composite"]),
    }

def dominates(a, b):
    vals_a = [a[k] for k in OBJECTIVES]
    vals_b = [b[k] for k in OBJECTIVES]
    return all(x <= y + 1e-12 for x, y in zip(vals_a, vals_b)) and \
           any(x < y - 1e-12 for x, y in zip(vals_a, vals_b))

def pareto_flags(records):
    flags = [True] * len(records)
    for i, a in enumerate(records):
        for j, b in enumerate(records):
            if i != j and dominates(b, a):
                flags[i] = False
                break
    return flags

def normalized_ideal_pick(records, flags):
    idx = [i for i, f in enumerate(flags) if f]
    if not idx:
        return None
    mins = {k: min(records[i][k] for i in idx) for k in OBJECTIVES}
    maxs = {k: max(records[i][k] for i in idx) for k in OBJECTIVES}
    best = None
    best_dist = float("inf")
    for i in idx:
        sq = 0.0
        for k in OBJECTIVES:
            den = maxs[k] - mins[k]
            x = 0.0 if den <= 1e-12 else (records[i][k] - mins[k]) / den
            sq += x*x
        d = sq ** 0.5
        key = (
            d, records[i]["deadlocks"], records[i]["conflicts"],
            records[i]["travel_time_s"], records[i]["distance_m"],
            records[i]["alpha"], records[i]["beta"], records[i]["gamma"],
            records[i]["delta"], records[i]["epsilon"], records[i]["zeta"]
        )
        if key < (best_dist, float("inf"), float("inf"), float("inf"),
                  float("inf"), float("inf"), float("inf"), float("inf"),
                  float("inf"), float("inf"), float("inf")):
            best_dist = d
            best = i
    return best

def main():
    t0 = time.perf_counter()
    print("="*78)
    print("PARETO ADAPTIVE KRUSKAL DATASET GENERATION")
    print("Source simulator: warehouse2.py")
    print("No fixed weighted objective is used for labels.")
    print("="*78)

    free = sorted(wh.FREE)
    rows = []
    state_rows = []
    scenario_meta = []

    for sid in range(N_SCENARIOS):
        # Ensure useful non-trivial routes.
        start = free[int(rng.integers(0, len(free)))]
        target = free[int(rng.integers(0, len(free)))]
        while target == start or abs(target[0]-start[0]) + abs(target[1]-start[1]) < 8:
            target = free[int(rng.integers(0, len(free)))]
        for local_state in range(STATES_PER_SCENARIO):
            state_id = sid * STATES_PER_SCENARIO + local_state
            mover_shift = int(rng.integers(0, 25))
            features, phases = make_state(sid, state_id, start, target, mover_shift)

            coeffs = sample_coefficients(CANDIDATES_PER_STATE)
            # Enhanced baseline is explicitly evaluated, not used as a label.
            candidates = [ENHANCED] + coeffs
            # Remove accidental duplicate of Enhanced.
            unique = []
            seen = set()
            for c in candidates:
                key = tuple(round(float(x), 10) for x in c)
                if key not in seen:
                    seen.add(key); unique.append(c)
            candidates = unique

            state_records = []
            for cid, c in enumerate(candidates):
                outcome = run_candidate(start, target, phases, c)
                rec = {
                    "scenario_id": sid,
                    "decision_state_id": state_id,
                    "candidate_id": cid,
                    **features,
                    "alpha": c[0], "beta": c[1], "gamma": c[2],
                    "delta": c[3], "epsilon": c[4], "zeta": c[5],
                    **outcome,
                    "is_enhanced_baseline": bool(np.allclose(c, ENHANCED)),
                }
                state_records.append(rec)

            flags = pareto_flags(state_records)
            pick = normalized_ideal_pick(state_records, flags)

            enhanced_i = next(i for i,r in enumerate(state_records)
                              if r["is_enhanced_baseline"])
            enhanced_pareto = flags[enhanced_i]
            selected = state_records[pick] if pick is not None else state_records[enhanced_i]

            for i, rec in enumerate(state_records):
                rec["pareto_efficient"] = bool(flags[i])
                rec["pareto_knee"] = bool(i == pick)
                rows.append(rec)

            state_rows.append({
                "scenario_id": sid,
                "decision_state_id": state_id,
                **features,
                "alpha": selected["alpha"], "beta": selected["beta"],
                "gamma": selected["gamma"], "delta": selected["delta"],
                "epsilon": selected["epsilon"], "zeta": selected["zeta"],
                "pareto_knee": True,
                "enhanced_pareto_efficient": bool(enhanced_pareto),
                "selected_beats_enhanced": bool(
                    dominates(selected, state_records[enhanced_i])
                ),
                "pareto_candidate_count": int(sum(flags)),
                "total_candidate_count": len(state_records),
                "selected_distance_m": selected["distance_m"],
                "selected_energy": selected["energy"],
                "selected_travel_time_s": selected["travel_time_s"],
                "selected_mean_congestion": selected["mean_congestion"],
                "selected_conflicts": selected["conflicts"],
                "selected_wait_steps": selected["wait_steps"],
                "selected_deadlocks": selected["deadlocks"],
                "selected_turns": selected["turns"],
                "selected_local_repairs": selected["local_repairs"],
                "enhanced_distance_m": state_records[enhanced_i]["distance_m"],
                "enhanced_energy": state_records[enhanced_i]["energy"],
                "enhanced_travel_time_s": state_records[enhanced_i]["travel_time_s"],
                "enhanced_mean_congestion": state_records[enhanced_i]["mean_congestion"],
                "enhanced_conflicts": state_records[enhanced_i]["conflicts"],
                "enhanced_wait_steps": state_records[enhanced_i]["wait_steps"],
                "enhanced_deadlocks": state_records[enhanced_i]["deadlocks"],
                "enhanced_turns": state_records[enhanced_i]["turns"],
                "enhanced_local_repairs": state_records[enhanced_i]["local_repairs"],
            })

            if (state_id + 1) % 5 == 0:
                print(f"[gen] completed {state_id+1}/{N_SCENARIOS*STATES_PER_SCENARIO} states "
                      f"({len(rows)} simulations)")

    all_df = pd.DataFrame(rows)
    state_df = pd.DataFrame(state_rows)
    all_df.to_csv(ALL_OUT, index=False)
    state_df.to_csv(STATE_OUT, index=False)

    info = {
        "seed": SEED,
        "simulator": "warehouse2.py",
        "n_scenarios": N_SCENARIOS,
        "states_per_scenario": STATES_PER_SCENARIO,
        "candidate_count_requested": CANDIDATES_PER_STATE,
        "actual_candidate_simulations": int(len(all_df)),
        "decision_states": int(len(state_df)),
        "pareto_efficient_candidates": int(all_df["pareto_efficient"].sum()),
        "enhanced_pareto_states": int(state_df["enhanced_pareto_efficient"].sum()),
        "selected_beats_enhanced_states": int(state_df["selected_beats_enhanced"].sum()),
        "methodology": {
            "label_source": "actual candidate simulation outcomes",
            "fixed_weighted_objective_for_labels": False,
            "pareto_objectives": OBJECTIVES,
            "dominance": "minimize all objectives; no weighted aggregation",
            "representative_selection": "normalized Euclidean distance to per-state ideal point among Pareto-efficient candidates",
            "enhanced_baseline_coefficients": ENHANCED,
        },
        "outputs": [ALL_OUT, STATE_OUT],
        "runtime_seconds": time.perf_counter() - t0,
    }
    with open(INFO_OUT, "w") as f:
        json.dump(info, f, indent=2)

    print("\n" + "="*78)
    print("PARETO DATASET GENERATION COMPLETE")
    print(f"Decision states              : {len(state_df)}")
    print(f"Candidate simulations        : {len(all_df)}")
    print(f"Pareto-efficient candidates  : {int(all_df['pareto_efficient'].sum())}")
    print(f"Enhanced Pareto-efficient states: {int(state_df['enhanced_pareto_efficient'].sum())}")
    print(f"Selected solution beats Enhanced: {int(state_df['selected_beats_enhanced'].sum())}")
    print(f"Runtime                       : {time.perf_counter()-t0:.1f}s")
    print(f"Output                       : {ALL_OUT}")
    print(f"Output                       : {STATE_OUT}")
    print(f"Info                         : {INFO_OUT}")
    print("\nSample state labels:")
    print(state_df[["decision_state_id","alpha","beta","gamma","delta","epsilon","zeta",
                     "selected_beats_enhanced","enhanced_pareto_efficient",
                     "selected_distance_m","selected_energy","selected_travel_time_s",
                     "enhanced_distance_m","enhanced_energy","enhanced_travel_time_s"]].head(10).to_string(index=False))
    print("="*78)

if __name__ == "__main__":
    main()
