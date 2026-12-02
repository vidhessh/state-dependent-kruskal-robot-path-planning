#!/usr/bin/env python3
"""
run_experiment.py
-----------------
Fully automatic Normal / Enhanced / Adaptive experiment runner around the
CURRENT warehouse2.py.

It imports warehouse2.py (the existing simulator), generates deterministic
free-cell targets, and for each target:

  1. Uses the live simulator's current bot position as the start.
  2. Calls Sim.set_target(target).
  3. warehouse2.py performs the one-time ML prediction for that target.
  4. warehouse2.py automatically runs Normal/Enhanced/Adaptive from the
     exact live click-time state and appends 3 rows to the comparison CSV.
  5. The live Adaptive simulation continues until arrival.
  6. The next target is generated from the new live bot position.

After all targets, analyze_results.py is run automatically.

IMPORTANT:
  - Put this file in the SAME directory as warehouse2.py.
  - The runner does not reimplement Kruskal, the ML model, or the metrics.
    It drives the existing warehouse2.py code so the experiment remains
    faithful to the simulator.
  - No GUI is opened.
  - The experiment CSV is reset by default so a 500-target run is exactly
    500 targets, not an accidental continuation of an older run.
  - Use --resume to continue an interrupted run instead.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


METHODS = ["Normal", "Enhanced", "Adaptive"]
DEFAULT_TARGETS = 500
DEFAULT_MAX_LIVE_STEPS = 6000
MIN_TARGET_MANHATTAN = 8
TARGET_COMPARISON_REL = Path("experiment_results") / "target_comparison_results.csv"


def parse_args():
    p = argparse.ArgumentParser(
        description="Run an automatic warehouse Normal/Enhanced/Adaptive experiment."
    )
    p.add_argument(
        "--targets",
        type=int,
        default=DEFAULT_TARGETS,
        choices=range(1, 1001),
        help="Number of automatic target episodes: 1..1000.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override warehouse2.RANDOM_SEED. Default: use warehouse2.py's value.",
    )
    p.add_argument(
        "--max-live-steps",
        type=int,
        default=DEFAULT_MAX_LIVE_STEPS,
        help="Maximum elapsed simulation ticks allowed for each LIVE Adaptive target.",
    )
    p.add_argument(
        "--target-seed",
        type=int,
        default=20260918,
        help="Independent deterministic RNG seed used only to choose target cells.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the existing comparison CSV instead of resetting it.",
    )
    p.add_argument(
        "--no-analysis",
        action="store_true",
        help="Do not automatically run analyze_results.py after the experiment.",
    )
    p.add_argument(
        "--analysis-script",
        default="analyze_results.py",
        help="Analysis script to run after completion.",
    )
    return p.parse_args()


def load_warehouse2(seed_override):
    """
    Import the user's current warehouse2.py. This is intentionally dynamic:
    the runner does not copy simulator logic into a second implementation.
    """
    module = importlib.import_module("warehouse2")
    if seed_override is not None:
        module.RANDOM_SEED = int(seed_override)
        np.random.seed(module.RANDOM_SEED)
    return module


def comparison_path(wh) -> Path:
    path = Path(wh.TARGET_COMPARISON_CSV_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def reset_comparison_csv(path: Path):
    if path.exists():
        path.unlink()
        print(f"[EXPERIMENT] reset -> {path}")


def existing_target_numbers(path: Path):
    if not path.exists():
        return set()

    ids = set()
    try:
        with path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    ids.add(int(row["target_number"]))
                except Exception:
                    pass
    except Exception as exc:
        raise RuntimeError(f"Could not read existing experiment CSV: {exc}") from exc
    return ids


def choose_target(wh, rng: random.Random, current_bot, used_targets):
    """
    Choose a deterministic free target sufficiently far from the current bot.

    The target generator deliberately uses only wh.FREE, so it never invents
    coordinates inside racks. It also avoids the current bot and recently
    used target coordinates where practical.
    """
    free = list(wh.FREE)
    if not free:
        raise RuntimeError("warehouse2.FREE is empty.")

    candidates = []
    fallback = []

    for cell in free:
        if cell == current_bot:
            continue

        d = abs(cell[0] - current_bot[0]) + abs(cell[1] - current_bot[1])
        if d >= MIN_TARGET_MANHATTAN:
            fallback.append(cell)
            if cell not in used_targets:
                candidates.append(cell)

    pool = candidates or fallback
    if not pool:
        raise RuntimeError(
            f"No valid target at least {MIN_TARGET_MANHATTAN} cells from {current_bot}."
        )

    return rng.choice(pool)


def verify_environment(wh):
    required = [
        "Sim",
        "FREE",
        "RANDOM_SEED",
        "TARGET_COMPARISON_CSV_PATH",
        "TARGET_COMPARISON_CSV_COLUMNS",
    ]
    missing = [x for x in required if not hasattr(wh, x)]
    if missing:
        raise RuntimeError(
            "Current warehouse2.py does not expose the expected experiment "
            f"interface. Missing: {missing}"
        )

    if not hasattr(wh.Sim, "set_target"):
        raise RuntimeError("warehouse2.Sim.set_target() is required.")

    # The synchronization fix relies on these functions/arguments.
    for name in ["run_target_comparison", "run_scenario", "collect_target_metrics"]:
        if not hasattr(wh, name):
            raise RuntimeError(f"warehouse2.py is missing {name}().")


def run_analysis(args):
    if args.no_analysis:
        print("[EXPERIMENT] automatic analysis disabled (--no-analysis)")
        return

    script = Path(args.analysis_script)
    if not script.exists():
        print(f"[EXPERIMENT][WARNING] analysis script not found: {script}")
        print("Run it later with: python3 analyze_results.py")
        return

    print("\n[EXPERIMENT] running automatic analysis...\n")
    result = subprocess.run(
        [sys.executable, str(script)],
        check=False,
    )
    if result.returncode != 0:
        print(
            f"[EXPERIMENT][WARNING] analyze_results.py exited with code "
            f"{result.returncode}"
        )


def main():
    args = parse_args()

    if args.targets < 1 or args.targets > 1000:
        raise SystemExit("--targets must be between 1 and 1000.")
    if args.max_live_steps < 1:
        raise SystemExit("--max-live-steps must be positive.")

    wh = load_warehouse2(args.seed)
    verify_environment(wh)

    csv_path = comparison_path(wh)

    if args.resume:
        existing = existing_target_numbers(csv_path)
        print(f"[EXPERIMENT] resume mode: {len(existing)} target IDs already present")
    else:
        reset_comparison_csv(csv_path)
        existing = set()

    # The live Sim starts at warehouse2.START_CELL and is the ONLY state
    # that advances from target to target. Each target comparison is handled
    # internally by warehouse2.py from an exact state snapshot.
    np.random.seed(wh.RANDOM_SEED)
    target_rng = random.Random(args.target_seed)

    sim = wh.Sim(silent=False)
    used_targets = set()

    print("\n" + "=" * 78)
    print("AUTOMATIC WAREHOUSE EXPERIMENT")
    print("=" * 78)
    print(f"warehouse2.py seed       : {wh.RANDOM_SEED}")
    print(f"automatic targets        : {args.targets}")
    print(f"target-selection seed    : {args.target_seed}")
    print(f"live max ticks / target  : {args.max_live_steps}")
    print(f"comparison CSV           : {csv_path}")
    print("methods                  : Normal / Enhanced / Adaptive")
    print("=" * 78 + "\n")

    completed = 0
    failed = 0
    started = time.perf_counter()

    while completed < args.targets:
        # Each target begins from the LIVE bot position.
        start = sim.bot

        target = choose_target(wh, target_rng, start, used_targets)
        used_targets.add(target)

        # set_target() in the current warehouse2.py:
        #   - captures the live state correctly,
        #   - predicts Adaptive exactly once,
        #   - runs the 3-way comparison using the same state and coefficients,
        #   - then starts the live Adaptive route.
        try:
            sim.set_target(target)

            elapsed_for_target = 0
            while not sim.arrived and elapsed_for_target < args.max_live_steps:
                sim.tick()
                elapsed_for_target += 1

            if not sim.arrived:
                failed += 1
                print(
                    f"\n[EXPERIMENT][WARNING] target {target} did not arrive "
                    f"within {args.max_live_steps} live ticks. "
                    "Stopping rather than silently recording an incomplete episode."
                )
                break

            completed += 1

            # Print a compact progress line in addition to warehouse2.py's
            # normal per-target terminal output.
            m = sim.m
            mean_c = m["cong_sum"] / m["cong_n"] if m["cong_n"] else 0.0
            print(
                f"[EXPERIMENT] completed {completed:4d}/{args.targets} "
                f"| target={target} "
                f"| live_steps={sim.step} "
                f"| distance={m['distance_m']:.2f}m "
                f"| energy={m['energy']:.2f} "
                f"| time={m['time_s']:.2f}s "
                f"| congestion={mean_c:.3f}"
            )

            # Make sure the live coefficient history is persisted after each
            # successful target, so an interrupted run does not lose history.
            sim.export_coeff_history()

            # Save a lightweight checkpoint after every target.
            checkpoint = {
                "completed_targets": completed,
                "failed_targets": failed,
                "last_start": start,
                "last_target": target,
                "last_live_steps": elapsed_for_target,
                "random_seed": wh.RANDOM_SEED,
                "target_seed": args.target_seed,
                "timestamp": time.time(),
            }
            checkpoint_path = Path("experiment_results") / "experiment_checkpoint.txt"
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(
                "\n".join(f"{k}={v}" for k, v in checkpoint.items()),
                encoding="utf-8",
            )

        except KeyboardInterrupt:
            print("\n[EXPERIMENT] interrupted by user.")
            print(
                f"[EXPERIMENT] completed targets before interruption: {completed}"
            )
            break
        except Exception as exc:
            failed += 1
            print(f"\n[EXPERIMENT][ERROR] target {target} failed: {exc}")
            raise

    runtime = time.perf_counter() - started

    print("\n" + "=" * 78)
    print("AUTOMATIC EXPERIMENT COMPLETE")
    print("=" * 78)
    print(f"Targets completed : {completed}")
    print(f"Targets failed    : {failed}")
    print(f"Requested         : {args.targets}")
    print(f"Runtime (s)       : {runtime:.2f}")
    print(f"Comparison CSV    : {csv_path}")
    print(f"Expected rows     : {completed * 3} (3 methods per completed target)")
    print("=" * 78)

    # Final sanity check: every completed target should have exactly one row
    # for each method. This checks the output, not the simulator's internals.
    try:
        ids = {}
        with csv_path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                tid = int(row["target_number"])
                ids.setdefault(tid, set()).add(row["method"])

        complete_ids = [tid for tid, methods in ids.items() if methods == set(METHODS)]
        incomplete_ids = [tid for tid, methods in ids.items() if methods != set(METHODS)]

        print(f"[EXPERIMENT] complete 3-method target groups: {len(complete_ids)}")
        if incomplete_ids:
            print(
                f"[EXPERIMENT][WARNING] incomplete target groups: "
                f"{incomplete_ids[:10]}"
                + (" ..." if len(incomplete_ids) > 10 else "")
            )
    except Exception as exc:
        print(f"[EXPERIMENT][WARNING] final CSV sanity check failed: {exc}")

    run_analysis(args)


if __name__ == "__main__":
    main()
