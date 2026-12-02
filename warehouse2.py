#!/usr/bin/env python3
# ============================================================================
#  ENHANCED KRUSKAL WAREHOUSE SIMULATOR  --  v2  (LIVE ANIMATED)
#
#  Implements "Research Paper Plan 1: The New Enhanced Kruskal Algorithm"
#      W_e(t)  = a*D' + b*E' + g*C'(t) + d*T'(t) + e*L' + z*(1-U')
#      W*_e(t) = W_e(t) + lambda * R_e(t)
#      A_e(t) = 0  ->  HARD constraint, edge deleted (never just penalised)
#
#  What you see on screen:
#      - dark blocks      = racks (static obstacles)
#      - blue squares     = other warehouse robots, MOVING every tick
#      - orange heatmap   = congestion field C(t), breathes as robots move
#      - grey web         = the current Enhanced-Kruskal MST backbone
#      - green line       = the bot's committed path
#      - red hatch        = pallet spill, a HARD blocked cell (A_e = 0)
#      - yellow dot       = the bot, driving cell by cell
#      - faint blue trail = where the bot has actually been
#
#  Usage:  python3 warehouse_ek_live.py
#          Click any free aisle cell to send the bot there. Click again at any
#          time to retarget mid-drive. Metrics stream to the terminal.
# ============================================================================

import os
import csv
import time
import warnings
from collections import deque

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation

# ============================================================================
#  SECTION 1 -- HARDCODED PARAMETERS  (Section 9 of the plan)
# ============================================================================

HEADLESS = False          # True = no window, scripted target, prints only
                          # (interactive GUI behavior is unchanged from the
                          # original simulator -- see Section 11 below for the
                          # automatic per-target Normal/Enhanced/Adaptive
                          # comparison, which now triggers from set_target()
                          # itself rather than from a separate run mode).
RANDOM_SEED = 42

GRID_ROWS = 24
GRID_COLS = 40
CELL_M = 0.5              # metres per cell

ROBOT_SPEED = 0.6         # m/s
ENERGY_PER_M = 0.85       # battery units per metre

START_CELL = (22, 1)      # charging dock
SCRIPTED_TARGET = (6, 34) # used when HEADLESS = True

# ---- animation timing ------------------------------------------------------
FRAME_MS = 30             # wall-clock ms per animation frame
SUBSTEPS = 3              # render frames per one grid step (motion smoothing)
                          # -> one cell every 90 ms of wall clock.
                          # NOTE: this is ANIMATION speed only. ROBOT_SPEED
                          # below is the modelled physics constant used in
                          # T_e(t); changing that changes the metrics.
MOVER_PERIOD = 3          # other robots advance one cell every N grid steps
                          # (raised from 2 so the bot outpaces the obstacles)
REPLAN_EVERY = 6          # periodic re-evaluation cadence, in grid steps
LOOKAHEAD = 6             # cells of path checked for conflicts each step
DEADLOCK_LIMIT = 12       # consecutive waits before declaring a deadlock
SWITCH_MARGIN = 0.12      # a periodic re-plan must beat the committed path by
                          # this fraction of W* before the bot will switch.
                          # Without it the MST flips every tick and the bot
                          # thrashes; hard blocks and deadlocks always override.
SPILL_AT_STEP = 26        # a pallet spill drops onto the path at this step

# ---- composite weight coefficients (must sum to 1.0) ----------------------
ALPHA = 0.30   # a : distance     D_e
BETA = 0.15    # b : energy       E_e
GAMMA = 0.20   # g : congestion   C_e(t)
DELTA = 0.20   # d : travel time  T_e(t)
EPSILON = 0.05 # e : load         L_e
ZETA = 0.10    # z : clearance    U_e   (BENEFIT criterion -> reversed)
COEFFS = (ALPHA, BETA, GAMMA, DELTA, EPSILON, ZETA)

LAMBDA = 0.50  # conflict / reservation penalty

# ---- static congestion sources: (row, col, radius, peak) ------------------
STATIC_HOTSPOTS = [
    (1, 5, 5.0, 0.90),     # inbound packing
    (1, 34, 5.0, 0.85),    # outbound packing
    (10, 20, 4.0, 0.55),   # central cross-aisle
    (22, 12, 3.5, 0.50),   # dock approach
]
MOVER_CONG_PEAK = 0.80     # congestion each moving robot radiates
MOVER_CONG_RADIUS = 2.5

# ---- moving obstacle robots: closed patrol loops through free aisles ------
PATROLS = [
    [(6, 2), (6, 37), (10, 37), (10, 2)],
    [(14, 38), (14, 3), (18, 3), (18, 38)],
    [(2, 30), (22, 30), (22, 20), (2, 20)],
    [(18, 12), (2, 12), (2, 21), (18, 21)],
    [(22, 38), (22, 2)],
]

# ============================================================================
#  SECTION 2 -- WAREHOUSE LAYOUT AND STATIC FIELDS
# ============================================================================

def build_grid():
    """0 = traversable aisle, 1 = rack."""
    g = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.uint8)
    for r0 in range(3, 22, 4):
        for c0 in range(4, 38, 9):
            g[r0:r0 + 3, c0:c0 + 7] = 1
    return g


GRID = build_grid()
FREE = {(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)
        if GRID[r, c] == 0}
NODES = sorted(FREE)
NODE_ID = {n: i for i, n in enumerate(NODES)}

RR, CC = np.mgrid[0:GRID_ROWS, 0:GRID_COLS]


def static_congestion():
    f = np.zeros((GRID_ROWS, GRID_COLS), dtype=float)
    for hr, hc, rad, peak in STATIC_HOTSPOTS:
        f += peak * np.exp(-((RR - hr) ** 2 + (CC - hc) ** 2) / (2 * rad * rad))
    return np.clip(f, 0.0, 1.0)


BASE_CONGESTION = static_congestion()


def clearance_field():
    """U_e : cells to the nearest rack, multi-source BFS."""
    INF = 10 ** 6
    d = np.full((GRID_ROWS, GRID_COLS), INF, dtype=float)
    q = deque()
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if GRID[r, c] == 1:
                d[r, c] = 0.0
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS and d[nr, nc] > d[r, c] + 1:
                d[nr, nc] = d[r, c] + 1
                q.append((nr, nc))
    d[d == INF] = 0.0
    return d


CLEARANCE = clearance_field()


def grid_bfs(src, dst):
    """Shortest cell path through free space, used to expand patrol loops."""
    if src == dst:
        return [src]
    prev = {src: None}
    q = deque([src])
    while q:
        cur = q.popleft()
        if cur == dst:
            break
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (cur[0] + dr, cur[1] + dc)
            if n in FREE and n not in prev:
                prev[n] = cur
                q.append(n)
    if dst not in prev:
        return [src]
    out, cur = [], dst
    while cur is not None:
        out.append(cur)
        cur = prev[cur]
    return out[::-1]


def expand_patrol(waypoints):
    loop = []
    for i in range(len(waypoints)):
        a = waypoints[i]
        b = waypoints[(i + 1) % len(waypoints)]
        seg = grid_bfs(a, b)
        loop.extend(seg[:-1])
    return loop if loop else [waypoints[0]]


# ============================================================================
#  SECTION 3 -- MOVING OBSTACLE ROBOTS
# ============================================================================

class Mover:
    """Another warehouse robot cycling a fixed patrol loop."""

    def __init__(self, waypoints, phase):
        self.loop = expand_patrol(waypoints)
        self.i = phase % len(self.loop)

    @property
    def cell(self):
        return self.loop[self.i]

    @property
    def next_cell(self):
        return self.loop[(self.i + 1) % len(self.loop)]

    def advance(self):
        self.i = (self.i + 1) % len(self.loop)


# ============================================================================
#  SECTION 4 -- GRAPH  G_t = (V, E_t)
# ============================================================================

def build_edges():
    """Edge list as [u, v, attrs]; attrs refreshed in place every re-plan."""
    edges = []
    for (r, c) in NODES:
        for dr, dc in ((0, 1), (1, 0)):
            n = (r + dr, c + dc)
            if n in FREE:
                edges.append([(r, c), n, {}])
    return edges


EDGES = build_edges()
INCIDENT = {n: [] for n in NODES}
for _E in EDGES:
    INCIDENT[_E[0]].append(_E)
    INCIDENT[_E[1]].append(_E)


def refresh_attributes(cong, reserved, blocked):
    """
    Recompute the raw attributes of every edge for the CURRENT time t.
      reserved : cells occupied / about to be occupied by other robots -> R_e
      blocked  : hard-unavailable cells (spill, maintenance)           -> A_e
    """
    for u, v, at in EDGES:
        d_cells = abs(u[0] - v[0]) + abs(u[1] - v[1])
        D = d_cells * CELL_M
        C = 0.5 * (cong[u] + cong[v])
        T = (D / ROBOT_SPEED) * (1.0 + 1.8 * C)
        clear = 0.5 * (CLEARANCE[u] + CLEARANCE[v])
        L = float(np.clip(1.0 / max(clear, 0.5), 0.0, 1.0))
        E = ENERGY_PER_M * D * (1.0 + 0.6 * C + 0.4 * L)
        at["D"], at["E"], at["C"], at["T"], at["L"], at["U"] = D, E, C, T, L, clear
        at["R"] = 1.0 if (u in reserved or v in reserved) else 0.0
        at["A"] = 0.0 if (u in blocked or v in blocked) else 1.0


# ============================================================================
#  SECTION 5 -- NORMALISATION AND COMPOSITE WEIGHT  (Sections 5.1 - 5.3)
# ============================================================================

def normalise_and_weight(coeffs=COEFFS, lam=LAMBDA):
    """
    Min-max normalise each attribute over the ACTIVE edge set, then form
        W_e  = a*D' + b*E' + g*C' + d*T' + e*L' + z*(1-U')     (U reversed)
        W*_e = W_e + lam * R_e
    Returns (active_edges, ranges).
    """
    a, b, g, d, e, z = coeffs
    active = [E for E in EDGES if E[2]["A"] > 0.0]
    if not active:
        return [], {}
    ranges = {}
    for k in ("D", "E", "C", "T", "L", "U"):
        vals = [E[2][k] for E in active]
        ranges[k] = (min(vals), max(vals))

    def mm(k, val):
        lo, hi = ranges[k]
        return 0.0 if hi - lo < 1e-12 else (val - lo) / (hi - lo)

    for E in active:
        at = E[2]
        W = (a * mm("D", at["D"]) + b * mm("E", at["E"]) +
             g * mm("C", at["C"]) + d * mm("T", at["T"]) +
             e * mm("L", at["L"]) + z * (1.0 - mm("U", at["U"])))
        at["W"] = W
        at["Wstar"] = W + lam * at["R"]
    return active, ranges


# ============================================================================
#  SECTION 6 -- UNION-FIND KRUSKAL  (Procedure steps 6-7)
# ============================================================================

class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1
        return True


def kruskal(active, key="Wstar"):
    t0 = time.perf_counter()
    uf = UnionFind(len(NODES))
    mst = []
    for E in sorted(active, key=lambda e: e[2][key]):
        if uf.union(NODE_ID[E[0]], NODE_ID[E[1]]):
            mst.append(E)
            if len(mst) == len(NODES) - 1:
                break
    return mst, time.perf_counter() - t0


# ============================================================================
#  SECTION 7 -- TREE ROUTING LAYER
# ============================================================================

def tree_adjacency(mst):
    adj = {n: [] for n in NODES}
    for u, v, at in mst:
        adj[u].append((v, at))
        adj[v].append((u, at))
    return adj


def tree_path(adj, start, goal):
    if start == goal:
        return [start], []
    prev = {start: (None, None)}
    q = deque([start])
    found = False
    while q and not found:
        cur = q.popleft()
        for nxt, at in adj[cur]:
            if nxt not in prev:
                prev[nxt] = (cur, at)
                if nxt == goal:
                    found = True
                    break
                q.append(nxt)
    if goal not in prev:
        return None, None
    nodes, attrs, cur = [goal], [], goal
    while prev[cur][0] is not None:
        attrs.append(prev[cur][1])
        cur = prev[cur][0]
        nodes.append(cur)
    return nodes[::-1], attrs[::-1]


# ============================================================================
#  SECTION 8 -- LOCAL DYNAMIC UPDATE  (Procedure steps 8-10)
# ============================================================================

def component_of(mst, removed, root):
    adj = {n: [] for n in NODES}
    for E in mst:
        if E is removed:
            continue
        adj[E[0]].append(E[1])
        adj[E[1]].append(E[0])
    seen, q = {root}, deque([root])
    while q:
        cur = q.popleft()
        for nxt in adj[cur]:
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return seen


def local_repair(mst, removed_edge):
    """
    Delete one tree edge and reconnect with the cheapest feasible edge that
    crosses the induced cut. Only the SMALLER side is scanned, which is exact
    because every cut edge has an endpoint there.
    Returns (new_mst, replacement, seconds, edges_reevaluated).
    """
    t0 = time.perf_counter()
    side = component_of(mst, removed_edge, removed_edge[0])
    small = side if len(side) * 2 <= len(NODES) else {n for n in NODES if n not in side}

    cands, seen = [], set()
    for n in small:
        for E in INCIDENT[n]:
            if id(E) not in seen:
                seen.add(id(E))
                cands.append(E)

    best, reeval = None, 0
    for E in cands:
        if E is removed_edge or E[2]["A"] <= 0.0:
            continue
        reeval += 1
        if (E[0] in side) != (E[1] in side):
            if best is None or E[2]["Wstar"] < best[2]["Wstar"]:
                best = E
    new_mst = [E for E in mst if E is not removed_edge]
    if best is not None:
        new_mst.append(best)
    return new_mst, best, time.perf_counter() - t0, reeval


# ============================================================================
#  SECTION 8B -- ADAPTIVE ML COEFFICIENT MODEL
#
#  The trained model does NOT choose the bot's route or coordinates.
#  It predicts six coefficients (alpha..zeta) that are fed into the SAME
#  W_e / W*_e composite-weight formula defined in Section 5, which then
#  feeds the SAME Kruskal MST + tree-routing pipeline from Sections 6-7.
# ============================================================================

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adaptive_model")
MODEL_FILE = os.path.join(MODEL_DIR, "adaptive_hist_gradient_boosting_model.joblib")
PREPROCESSOR_FILE = os.path.join(MODEL_DIR, "adaptive_preprocessor.joblib")
BUNDLE_FILE = os.path.join(MODEL_DIR, "adaptive_kruskal_model_bundle.joblib")

# exact feature order the NEW trained model was trained on (500 scenarios /
# 3,000 decision states -> adaptive_model/). This replaces the previous
# 14-feature schema: "scenario_type", "moving_robot_count" and
# "congestion_max_current" are NOT part of this model and must never be fed
# to it.
FEATURE_COLUMNS = [
    "bot_row",
    "bot_col",
    "target_row",
    "target_col",
    "distance_to_target_cells",
    "distance_to_target_m",
    "cong_scale",
    "congestion_mean_current",
    "congestion_min_current",
    "route_mean_clearance_current",
    "route_min_clearance_current",
]

# exact target order the model was trained to predict
TARGET_COLUMNS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]

# Section 5's Enhanced fallback -- identical to the module's default COEFFS
ENHANCED_FALLBACK = (0.30, 0.15, 0.20, 0.20, 0.05, 0.10)

# ---- Section 11: fixed coefficient sets for the 3-way comparison ----------
# ENHANCED_COEFFS is just the project's existing fixed Enhanced-Kruskal
# coefficients (Section 1 / ENHANCED_FALLBACK), named explicitly here so the
# comparison experiment's intent is unambiguous.
ENHANCED_COEFFS = (0.30, 0.15, 0.20, 0.20, 0.05, 0.10)

# NORMAL_COEFFS: standard_kruskal.py was NOT included in this conversation
# (only warehouse2.py has been shared), so its exact edge-weight formula
# could not be inspected here. warehouse2.py itself has no separate
# "Normal Kruskal" edge-weight function of its own -- Sections 5-7
# (normalise_and_weight / kruskal / tree_path) are a single generic
# weighted-MST pipeline that is parameterised by whichever 6 coefficients
# are handed to it. Until standard_kruskal.py is provided, "Normal Kruskal"
# is represented, WITHOUT adding a second implementation, as that exact
# same pipeline run with alpha=1 and every other coefficient at 0: a
# classic single-criterion (distance-only) minimum spanning tree, still
# subject to the same hard blocks (A_e) and the same lambda*R reservation
# penalty as every other run. This keeps the SAME W* formula
# (W + lambda*R) and the SAME normalise_and_weight()/kruskal()/tree_path()
# code path for all 3 methods. If standard_kruskal.py defines Normal
# Kruskal differently, share that file and only this constant (plus, if
# needed, run_scenario()'s "normal" branch) needs to change -- nothing
# else in Sections 5-7 or Section 11 depends on this specific value.
NORMAL_COEFFS = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)

_ADAPTIVE_MODEL = None
_ADAPTIVE_PREPROCESSOR = None
_ADAPTIVE_BUNDLE = None
_ADAPTIVE_FEATURE_ORDER = FEATURE_COLUMNS
_ADAPTIVE_READY = None   # None = not attempted yet, True/False after first attempt


def _has_predict(o):
    return hasattr(o, "predict") and callable(getattr(o, "predict"))


def _has_transform(o):
    return hasattr(o, "transform") and callable(getattr(o, "transform"))


class _MultiTargetEstimatorWrapper:
    """
    Wraps several already-fitted single-output estimators (one per
    coefficient) behind a single .predict(X) -> shape (n, 6) call, so the
    rest of the file can treat it exactly like one multi-output estimator.
    Used ONLY if the on-disk object turns out to be a collection of six
    per-target regressors instead of one combined regressor. Never fits,
    refits, or otherwise trains anything -- it only calls .predict() on
    estimators that are already trained and already on disk.
    """
    def __init__(self, estimators_in_target_order, target_names):
        self._estimators = estimators_in_target_order
        self._target_names = target_names

    def predict(self, X):
        cols = [np.asarray(est.predict(X)).reshape(-1, 1) for est in self._estimators]
        return np.hstack(cols)


def _extract_estimator(obj, label):
    """
    Given whatever joblib.load() actually returned for `label`, locate and
    return the real fitted estimator (the object exposing .predict()).
    Handles the object already being the estimator, being a dict/bundle
    that wraps it under some key, being a dict of six per-coefficient
    estimators, or a bundle nesting any of the above. Prints exactly what
    it finds instead of assuming a key name, per the debugging requirement
    to inspect the actual structure rather than guess it. Returns None if
    nothing usable is found (caller decides how to fail).
    """
    if obj is None:
        return None
    if _has_predict(obj):
        return obj

    if isinstance(obj, dict):
        print(f"[ADAPTIVE] '{label}' loaded as a dict -- inspecting its "
              f"actual contents to locate the trained estimator:")
        for k, v in obj.items():
            print(f"    key={k!r:32s} type={type(v)}")

        # 1) common single-estimator container key names
        preferred_keys = [
            "model", "estimator", "regressor", "best_estimator_",
            "best_estimator", "trained_model", "sklearn_model",
            "hist_gradient_boosting_model", "gbr", "clf", "pipeline",
        ]
        for k in preferred_keys:
            if k in obj and _has_predict(obj[k]):
                print(f"[ADAPTIVE] '{label}[{k!r}]' exposes .predict() -- "
                      f"using it as the trained estimator.")
                return obj[k]

        # 2) a dict of six separate per-coefficient estimators, keyed by
        #    the exact target names this project always predicts
        target_keys_present = [t for t in TARGET_COLUMNS
                                if t in obj and _has_predict(obj[t])]
        if len(target_keys_present) == len(TARGET_COLUMNS):
            print(f"[ADAPTIVE] '{label}' contains six separate per-coefficient "
                  f"estimators keyed by {TARGET_COLUMNS} -- wrapping them into "
                  f"one combined multi-output predictor (no retraining).")
            return _MultiTargetEstimatorWrapper(
                [obj[t] for t in TARGET_COLUMNS], TARGET_COLUMNS)

        # 3) a list/tuple of six per-target estimators under some key,
        #    assumed already in TARGET_COLUMNS order
        for k, v in obj.items():
            if isinstance(v, (list, tuple)) and len(v) == len(TARGET_COLUMNS) \
                    and all(_has_predict(e) for e in v):
                print(f"[ADAPTIVE] '{label}[{k!r}]' is a list of six fitted "
                      f"estimators -- assuming {TARGET_COLUMNS} order and "
                      f"wrapping into one combined multi-output predictor.")
                return _MultiTargetEstimatorWrapper(list(v), TARGET_COLUMNS)

        # 4) a nested dict that itself wraps the estimator
        for k, v in obj.items():
            if isinstance(v, dict):
                nested = _extract_estimator(v, f"{label}[{k!r}]")
                if nested is not None:
                    return nested

        # 5) last resort -- any single value in this dict that predicts
        found = [(k, v) for k, v in obj.items() if _has_predict(v)]
        if len(found) == 1:
            k, v = found[0]
            print(f"[ADAPTIVE] using '{label}[{k!r}]' as the trained estimator "
                  f"(the only value in this dict that exposes .predict()).")
            return v
        if len(found) > 1:
            raise RuntimeError(
                f"ambiguous estimator in {label}: multiple values expose "
                f".predict(): {[kk for kk, _ in found]}. Refusing to choose "
                f"one silently because that could run the wrong trained model."
            )

        return None

    return None


def _extract_preprocessor(obj, label):
    """
    Same idea as _extract_estimator, but for the fitted preprocessor (the
    object exposing .transform()). See _extract_estimator's docstring.
    """
    if obj is None:
        return None
    if _has_transform(obj):
        return obj

    if isinstance(obj, dict):
        print(f"[ADAPTIVE] '{label}' loaded as a dict -- inspecting its "
              f"actual contents to locate the trained preprocessor:")
        for k, v in obj.items():
            print(f"    key={k!r:32s} type={type(v)}")

        preferred_keys = [
            "preprocessor", "scaler", "pipeline", "column_transformer",
            "ct", "transformer",
        ]
        for k in preferred_keys:
            if k in obj and _has_transform(obj[k]):
                print(f"[ADAPTIVE] '{label}[{k!r}]' exposes .transform() -- "
                      f"using it as the trained preprocessor.")
                return obj[k]

        for k, v in obj.items():
            if isinstance(v, dict):
                nested = _extract_preprocessor(v, f"{label}[{k!r}]")
                if nested is not None:
                    return nested

        found = [(k, v) for k, v in obj.items() if _has_transform(v)]
        if len(found) == 1:
            k, v = found[0]
            print(f"[ADAPTIVE] using '{label}[{k!r}]' as the trained "
                  f"preprocessor (the only value in this dict that exposes "
                  f".transform()).")
            return v
        if len(found) > 1:
            raise RuntimeError(
                f"ambiguous preprocessor in {label}: multiple values expose "
                f".transform(): {[kk for kk, _ in found]}. Refusing to choose "
                f"one silently because that could use the wrong preprocessing."
            )

        return None

    return None


def _load_adaptive_assets():
    """Load the three trained artefacts once. Never retrains, never refits."""
    global _ADAPTIVE_MODEL, _ADAPTIVE_PREPROCESSOR, _ADAPTIVE_BUNDLE
    global _ADAPTIVE_FEATURE_ORDER, _ADAPTIVE_READY
    if _ADAPTIVE_READY is not None:
        return
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _raw_model_obj = joblib.load(MODEL_FILE)
            _raw_preprocessor_obj = joblib.load(PREPROCESSOR_FILE)
            try:
                _ADAPTIVE_BUNDLE = joblib.load(BUNDLE_FILE)
            except Exception:
                _ADAPTIVE_BUNDLE = None

        # THE ACTUAL BUG: MODEL_FILE / PREPROCESSOR_FILE (and/or BUNDLE_FILE)
        # can each be either the raw fitted object itself, OR a dict/bundle
        # that WRAPS it under some key -- which is what was happening here
        # (.predict() was being called directly on that dict). The two
        # helpers below unwrap whatever structure is actually on disk
        # instead of assuming fixed key names, and print exactly what they
        # find so the real structure is visible in the terminal output.
        print(f"[ADAPTIVE][DEBUG] raw model object type: {type(_raw_model_obj)}")

        _ADAPTIVE_MODEL = _extract_estimator(
            _raw_model_obj, "adaptive_hist_gradient_boosting_model.joblib")
        _ADAPTIVE_PREPROCESSOR = _extract_preprocessor(
            _raw_preprocessor_obj, "adaptive_preprocessor.joblib")

        # If either file didn't directly yield a usable object, the bundle
        # file may hold it instead.
        if _ADAPTIVE_MODEL is None and _ADAPTIVE_BUNDLE is not None:
            _ADAPTIVE_MODEL = _extract_estimator(
                _ADAPTIVE_BUNDLE, "adaptive_kruskal_model_bundle.joblib")
        if _ADAPTIVE_PREPROCESSOR is None and _ADAPTIVE_BUNDLE is not None:
            _ADAPTIVE_PREPROCESSOR = _extract_preprocessor(
                _ADAPTIVE_BUNDLE, "adaptive_kruskal_model_bundle.joblib")

        if _ADAPTIVE_MODEL is None:
            raise RuntimeError(
                "could not locate a fitted estimator exposing .predict() in "
                f"{MODEL_FILE!r} or {BUNDLE_FILE!r} -- see the key/type dump "
                f"printed above for the actual on-disk structure.")
        if _ADAPTIVE_PREPROCESSOR is None:
            raise RuntimeError(
                "could not locate a fitted preprocessor exposing .transform() "
                f"in {PREPROCESSOR_FILE!r} or {BUNDLE_FILE!r} -- see the "
                f"key/type dump printed above for the actual on-disk structure.")

        # The standalone trained model + preprocessor are authoritative.
        # The bundle is metadata only and MUST NOT override the 11-feature
        # schema used by the actual 500-scenario/3,000-state training run.
        _ADAPTIVE_FEATURE_ORDER = list(FEATURE_COLUMNS)

        print(f"[ADAPTIVE] resolved estimator type   : {type(_ADAPTIVE_MODEL)}")
        print(f"[ADAPTIVE] resolved preprocessor type : {type(_ADAPTIVE_PREPROCESSOR)}")
        if not _has_predict(_ADAPTIVE_MODEL):
            raise TypeError(
                f"resolved adaptive model has no callable predict(): {type(_ADAPTIVE_MODEL)}")
        if not _has_transform(_ADAPTIVE_PREPROCESSOR):
            raise TypeError(
                f"resolved adaptive preprocessor has no callable transform(): {type(_ADAPTIVE_PREPROCESSOR)}")

        _ADAPTIVE_READY = True
        print(f"[ADAPTIVE] loaded trained model + preprocessor from {MODEL_DIR}/")
        print(f"[ADAPTIVE] active feature order ({len(_ADAPTIVE_FEATURE_ORDER)} features):")
        for i, k in enumerate(_ADAPTIVE_FEATURE_ORDER):
            print(f"    [{i}] {k}")

        # The bundle's feature order must match the 11-feature schema this
        # model was trained on. If it doesn't -- e.g. it still carries the
        # old scenario_type / moving_robot_count / congestion_max_current
        # columns -- do NOT silently substitute or reorder anything. Surface
        # it loudly instead.
        expected = list(FEATURE_COLUMNS)
        # If stale bundle metadata exists, report it but NEVER replace the
        # authoritative runtime/training schema. This is intentionally a
        # warning rather than a fatal error because the standalone fitted
        # preprocessor/model are the artifacts actually used for inference.
        if isinstance(_ADAPTIVE_BUNDLE, dict) and _ADAPTIVE_BUNDLE.get("feature_columns"):
            bundle_features = list(_ADAPTIVE_BUNDLE["feature_columns"])
            if bundle_features != expected:
                missing = sorted(set(expected) - set(bundle_features))
                unexpected = sorted(set(bundle_features) - set(expected))
                print("[ADAPTIVE][WARNING] stale bundle feature metadata detected; "
                      "ignoring it for runtime inference.")
                print(f"    bundle feature_columns: {bundle_features}")
                print(f"    required trained schema: {expected}")
                if missing:
                    print(f"    missing from bundle metadata: {missing}")
                if unexpected:
                    print(f"    extra in bundle metadata: {unexpected}")

        if _ADAPTIVE_FEATURE_ORDER != expected:
            raise RuntimeError("internal feature-order error: runtime schema changed")

        # target order -- this file always predicts/consumes alpha..zeta in
        # exactly this order; if the bundle records its own target order,
        # verify it matches rather than assuming.
        bundle_targets = (
            list(_ADAPTIVE_BUNDLE["target_columns"])
            if isinstance(_ADAPTIVE_BUNDLE, dict) and _ADAPTIVE_BUNDLE.get("target_columns")
            else None
        )
        print("[ADAPTIVE] target order:")
        print(f"    {TARGET_COLUMNS}")
        if bundle_targets is not None and bundle_targets != TARGET_COLUMNS:
            raise RuntimeError(
                f"trained model target order {bundle_targets} does not match "
                f"the required order {TARGET_COLUMNS}. Refusing to map "
                "predictions to the wrong coefficient names."
            )

        _diagnose_model_sensitivity()
    except Exception as exc:
        _ADAPTIVE_READY = False
        print(f"[ADAPTIVE] could not load trained model ({exc}) "
              f"-- every replan will use the Enhanced fallback coefficients.")


def _diagnose_model_sensitivity():
    """
    Section 6 diagnostic. Runs the trained model on several deliberately
    different (bot, target, congestion) feature vectors and reports whether
    the six output coefficients actually change. This never alters what
    gets predicted at runtime -- it only prints a report once, right after
    the model/preprocessor are loaded, so a collapsed/insensitive model is
    surfaced immediately instead of being mistaken for a wiring bug.
    """
    # Build test states from real (bot, target) pairs that are actually
    # free/traversable cells in the current warehouse grid, and derive
    # every other feature (distance, clearance, congestion) from the SAME
    # real fields the runtime uses (BASE_CONGESTION, CLEARANCE, grid_bfs).
    # No arbitrary/unverified coordinates.
    candidate_pairs = [
        ("new_target", START_CELL, (2, 2)),
        ("new_target", START_CELL, (6, 34)),
        ("blocked", (2, 30), (18, 38)),
        ("deadlock", (12, 20), (12, 21)),
    ]

    free_mask = (GRID == 0)
    base_free = BASE_CONGESTION[free_mask]
    cong_mean = float(base_free.mean())
    cong_max = float(base_free.max())
    cong_min = float(base_free.min())

    test_rows = []
    test_labels = []
    for scenario, bot, tgt in candidate_pairs:
        bot = nearest_free(*bot)
        tgt = nearest_free(*tgt)
        dist_cells = abs(bot[0] - tgt[0]) + abs(bot[1] - tgt[1])
        route_cells = grid_bfs(bot, tgt) if bot != tgt else [bot]
        route_clear = [CLEARANCE[c] for c in route_cells] or [0.0]
        # scenario label is for the printed diagnostic report only -- it is
        # NOT part of the 11-feature schema and is never fed to the model.
        test_labels.append(scenario)
        test_rows.append({
            "bot_row": float(bot[0]), "bot_col": float(bot[1]),
            "target_row": float(tgt[0]), "target_col": float(tgt[1]),
            "distance_to_target_cells": float(dist_cells),
            "distance_to_target_m": float(dist_cells * CELL_M),
            "cong_scale": 0.0,
            "congestion_mean_current": cong_mean,
            "congestion_min_current": cong_min,
            "route_mean_clearance_current": float(np.mean(route_clear)),
            "route_min_clearance_current": float(np.min(route_clear)),
        })

    outputs = []
    try:
        for row in test_rows:
            r = {k: row.get(k) for k in _ADAPTIVE_FEATURE_ORDER}
            X_raw = pd.DataFrame([r], columns=_ADAPTIVE_FEATURE_ORDER)
            X = _ADAPTIVE_PREPROCESSOR.transform(X_raw)
            raw_pred = np.asarray(_ADAPTIVE_MODEL.predict(X)).reshape(-1)[:6]

            if not np.all(np.isfinite(raw_pred)):
                print(f"[ADAPTIVE][WARNING] model produced non-finite raw "
                      f"prediction {raw_pred.tolist()} -- treating as invalid.")
                outputs.append(ENHANCED_FALLBACK)
                continue

            pred = np.clip(raw_pred, 0.0, None)
            if np.any(pred < 0.0):
                print("[ADAPTIVE][WARNING] negative value survived clipping "
                      "-- treating as invalid.")
                outputs.append(ENHANCED_FALLBACK)
                continue

            total = float(pred.sum())
            if total <= 1e-12:
                outputs.append(ENHANCED_FALLBACK)
                continue
            coeffs = tuple((pred / total).tolist())
            coeff_sum = sum(coeffs)
            if abs(coeff_sum - 1.0) > 1e-6:
                print(f"[ADAPTIVE][WARNING] normalized coefficients sum to "
                      f"{coeff_sum:.6f}, not 1.0 -- treating as invalid.")
                outputs.append(ENHANCED_FALLBACK)
                continue
            outputs.append(coeffs)
    except Exception as exc:
        print(f"[ADAPTIVE] model sensitivity diagnostic failed to run ({exc})")
        return

    print("[ADAPTIVE] model sensitivity diagnostic -- feeding 4 clearly different "
          "VALID (bot, target) states through the trained model:")
    for row, out in zip(test_rows, outputs):
        print(f"    bot=({row['bot_row']:.0f},{row['bot_col']:.0f}) "
              f"target=({row['target_row']:.0f},{row['target_col']:.0f}) "
              f"dist={row['distance_to_target_cells']:.0f}  ->  "
              f"coeffs=({', '.join(f'{c:.3f}' for c in out)})")

    spread = max(max(abs(o[i] - outputs[0][i]) for o in outputs) for i in range(6))
    if spread < 1e-3:
        print("[ADAPTIVE][WARNING] Trained model is producing the same coefficients "
              "for substantially different feature vectors. The model appears "
              "insensitive/collapsed to a nearly constant prediction (e.g. it is "
              "predicting close to the training-set mean regardless of input). "
              "This is a MODEL problem, not a wiring problem -- consider retraining "
              "adaptive_hist_gradient_boosting_model.joblib on data with more varied "
              "(bot, target, congestion) examples.")
    else:
        print(f"[ADAPTIVE] model responds to varied inputs (max coefficient spread "
              f"across the 4 test vectors = {spread:.3f}).")


def build_adaptive_features(sim, reason):
    """
    Convert the CURRENT simulation state (current bot position, current
    target, current congestion field, current movers) into the exact
    feature row the model was trained on.
    """
    bot = sim.bot
    tgt = sim.target if sim.target is not None else sim.bot
    dist_cells = abs(bot[0] - tgt[0]) + abs(bot[1] - tgt[1])

    cong = sim.congestion()
    free_mask = (GRID == 0)
    cong_free = cong[free_mask]
    base_free = BASE_CONGESTION[free_mask]

    route_cells = grid_bfs(bot, tgt) if bot != tgt else [bot]
    route_clear = [CLEARANCE[c] for c in route_cells] or [0.0]

    return {
        "bot_row": float(bot[0]),
        "bot_col": float(bot[1]),
        "target_row": float(tgt[0]),
        "target_col": float(tgt[1]),
        "distance_to_target_cells": float(dist_cells),
        "distance_to_target_m": float(dist_cells * CELL_M),
        "cong_scale": float(np.clip(cong_free.mean() - base_free.mean(), 0.0, 1.0)),
        "congestion_mean_current": float(cong_free.mean()),
        "congestion_min_current": float(cong_free.min()),
        "route_mean_clearance_current": float(np.mean(route_clear)),
        "route_min_clearance_current": float(np.min(route_clear)),
    }


_LAST_ADAPTIVE_FEATURES = None   # diagnostics only -- NOT used to skip/reuse predictions
_LAST_ADAPTIVE_COEFFS = None     # diagnostics only -- NOT used to skip/reuse predictions


def predict_adaptive_coefficients(bot_position, target_position, features, verbose=True):
    """
    bot_position, target_position, features -> preprocessor -> model ->
    six coefficients (Section 5).

    This function makes ONE fresh call to the model every single time it
    is invoked. It never stores or reuses a previous prediction -- there is
    no module-level or instance-level cache of the coefficient vector here.
    Clips negatives to 0, normalises to sum 1, and falls back to the
    Enhanced fallback on any invalid prediction or load/inference error.

    DIAGNOSTIC: if the (bot, target) / feature vector changed since the
    last call but the returned coefficients are (almost) identical, that
    means the *model itself* is not responding to its inputs -- not that
    this code cached anything. A warning is printed in that case so it is
    easy to tell "wiring bug" apart from "model needs retraining".

    verbose=False (used by the Section 11 silent comparison sims) suppresses
    the feature-dump / diagnostic prints below -- it never changes what is
    computed or returned, only what is printed.

    Returns (coeffs_tuple, used_model_bool).
    """
    global _LAST_ADAPTIVE_FEATURES, _LAST_ADAPTIVE_COEFFS
    _load_adaptive_assets()

    if verbose:
        print("[ADAPTIVE] NEW TARGET prediction")
        print(f"[ADAPTIVE] bot={bot_position}")
        print(f"[ADAPTIVE] target={target_position}")
        for k in _ADAPTIVE_FEATURE_ORDER:
            print(f"    feature  {k:28s} = {features.get(k)}")

    if not _ADAPTIVE_READY:
        coeffs, used_model = ENHANCED_FALLBACK, False
    else:
        try:
            row = {k: features[k] for k in _ADAPTIVE_FEATURE_ORDER}
            X_raw = pd.DataFrame([row], columns=_ADAPTIVE_FEATURE_ORDER)
            X = _ADAPTIVE_PREPROCESSOR.transform(X_raw)
            raw_pred = np.asarray(_ADAPTIVE_MODEL.predict(X)).reshape(-1)[:6]
            if raw_pred.size < 6 or not np.all(np.isfinite(raw_pred)):
                if verbose:
                    print(f"[ADAPTIVE] prediction invalid (size={raw_pred.size}, "
                          f"finite={np.all(np.isfinite(raw_pred))}) -- using "
                          f"Enhanced fallback this step.")
                coeffs, used_model = ENHANCED_FALLBACK, False
            else:
                pred = np.clip(raw_pred, 0.0, None)
                total = float(pred.sum())
                if total <= 1e-12:
                    coeffs, used_model = ENHANCED_FALLBACK, False
                else:
                    coeffs = tuple((pred / total).tolist())
                    if abs(sum(coeffs) - 1.0) > 1e-6:
                        if verbose:
                            print(f"[ADAPTIVE] normalized coefficients sum to "
                                  f"{sum(coeffs):.6f} (expected 1.0) -- using "
                                  f"Enhanced fallback this step.")
                        coeffs, used_model = ENHANCED_FALLBACK, False
                    else:
                        used_model = True
        except Exception as exc:
            if verbose:
                print(f"[ADAPTIVE] prediction failed ({exc}) -- using Enhanced fallback this step.")
            coeffs, used_model = ENHANCED_FALLBACK, False

    # ---- diagnostic: did the INPUT change but the OUTPUT stay the same? ----
    if verbose and used_model and _LAST_ADAPTIVE_FEATURES is not None and _LAST_ADAPTIVE_COEFFS is not None:
        input_changed = any(
            abs(float(features.get(k, 0.0)) - float(_LAST_ADAPTIVE_FEATURES.get(k, 0.0))) > 1e-9
            for k in _ADAPTIVE_FEATURE_ORDER
            if isinstance(features.get(k), (int, float))
        )
        output_same = all(abs(a - b) < 1e-6 for a, b in zip(coeffs, _LAST_ADAPTIVE_COEFFS))
        if input_changed and output_same:
            print("[ADAPTIVE][WARNING] Input features changed since the previous prediction "
                  "(see the feature dump above -- this IS a fresh bot/target pair, nothing "
                  "was cached or reused) but the model returned the SAME six coefficients "
                  "again. This points to the TRAINED MODEL being insensitive to its inputs "
                  "-- e.g. it collapsed to predicting the mean training target during "
                  "fitting. Check adaptive_hist_gradient_boosting_model.joblib / "
                  "adaptive_preprocessor.joblib, or retrain on data with more varied "
                  "(bot, target) pairs.")

    _LAST_ADAPTIVE_FEATURES = dict(features)
    _LAST_ADAPTIVE_COEFFS = coeffs

    return coeffs, used_model


# ============================================================================
#  SECTION 9 -- SIMULATION STATE
# ============================================================================

class Sim:
    def __init__(self, silent=False):
        # silent=True is used ONLY by the Section 11 per-target comparison
        # (Normal/Enhanced/Adaptive throwaway evaluation runs) so they
        # produce no terminal spam and never touch adaptive_coeff_history.csv.
        # The live/interactive GUI simulation always uses silent=False (the
        # default) and behaves EXACTLY as before.
        self.silent = silent
        np.random.seed(RANDOM_SEED)
        self.movers = [Mover(wp, i * 7) for i, wp in enumerate(PATROLS)]
        self.blocked = set()
        self.bot = START_CELL
        self.prev_bot = START_CELL
        self.run_start = START_CELL
        self.target = None
        self.path = []
        self.path_attrs = []
        self.mst = []
        self.trail = [START_CELL]

        self.step = 0
        self.waits = 0
        self.arrived = False

        # ---- Adaptive ML coefficient state (Section 3-5, 15) ---------------
        # self.last_coeffs / self.adaptive_coeffs is the SINGLE source of
        # truth for "the coefficients currently in force". It is set ONLY by
        # adaptive_predict() (one fresh ML call per NEW TARGET click) and is
        # then reused, unchanged, by every periodic/forced replan() call for
        # that same target -- see replan() below.
        self.last_coeffs = ENHANCED_FALLBACK
        self.adaptive_coeffs = ENHANCED_FALLBACK
        self.last_used_model = False
        self.coeff_history = []
        self.target_id = 0

        # ---- metrics (Section 10) ------------------------------------------
        self.m = {"distance_m": 0.0, "energy": 0.0, "time_s": 0.0,
                  "composite": 0.0, "conflicts": 0, "deadlocks": 0,
                  "turns": 0, "replans": 0, "repairs": 0, "waits": 0,
                  "rejected": 0,
                  "cong_sum": 0.0, "cong_n": 0, "update_ms": [],
                  "reeval": [], "build_ms": []}
        self.log = []

    # ---- environment -------------------------------------------------------
    def congestion(self):
        f = BASE_CONGESTION.copy()
        for mv in self.movers:
            r, c = mv.cell
            f += MOVER_CONG_PEAK * np.exp(
                -((RR - r) ** 2 + (CC - c) ** 2) /
                (2 * MOVER_CONG_RADIUS ** 2))
        return np.clip(f, 0.0, 1.0)

    def reserved_cells(self):
        s = set()
        for mv in self.movers:
            s.add(mv.cell)
            s.add(mv.next_cell)
        return s

    def occupied_now(self):
        return {mv.cell for mv in self.movers}

    # ---- Adaptive ML coefficient prediction (Sections 3-5, 13, 15) --------
    # This is the ONLY function in the whole simulator that is allowed to
    # call predict_adaptive_coefficients(). It is called exactly ONCE per
    # NEW TARGET click, from set_target() below -- never from replan(),
    # never from tick(), never from periodic/blocked/deadlock/reservation
    # handling. That is what turns "one ML prediction per bot movement"
    # into "one ML prediction per clicked target".
    def adaptive_predict(self, reason):
        """
        CURRENT bot position + NEWLY CLICKED target + CURRENT warehouse
        state -> fresh feature vector -> preprocessor -> ML model -> six
        coefficients -> normalised alpha..zeta. Always built against
        self.bot (never the original run-start cell) and self.target (the
        target that was just clicked). Sets self.adaptive_coeffs /
        self.last_coeffs, which replan() then reuses for this target until
        the next click.
        """
        current_bot = self.bot
        current_target = self.target
        features = build_adaptive_features(self, reason)
        coeffs, used_model = predict_adaptive_coefficients(
            current_bot, current_target, features, verbose=not self.silent)
        self.last_coeffs = coeffs
        self.adaptive_coeffs = coeffs
        self.last_used_model = used_model
        a, b, g, d, e, z = coeffs
        self.event(f"[ADAPTIVE] coeffs:")
        self.event(f"    alpha={a:.3f} beta={b:.3f} gamma={g:.3f} "
                   f"delta={d:.3f} epsilon={e:.3f} zeta={z:.3f}  lambda={LAMBDA:.3f}"
                   f"  source={'ML model' if used_model else 'Enhanced fallback'}")

        # one history row per PREDICTION (i.e. per target click) -- not
        # per replan/movement. See Section 14 requirement.
        self.coeff_history.append({
            "target_id": self.target_id,
            "target": current_target,
            "reason": reason,
            "bot_row": current_bot[0], "bot_col": current_bot[1],
            "target_row": current_target[0], "target_col": current_target[1],
            "alpha": coeffs[0], "beta": coeffs[1], "gamma": coeffs[2],
            "delta": coeffs[3], "epsilon": coeffs[4], "zeta": coeffs[5],
            "lambda": LAMBDA,
            "used_model": used_model,
            "source": "ML model" if used_model else "fallback",
        })
        return coeffs

    # ---- planning ------------------------------------------------------
    # replan() NEVER predicts. It only ever consumes self.adaptive_coeffs
    # (set once per target click by adaptive_predict() above) and rebuilds
    # the weighted graph / re-runs the existing Kruskal MST / re-extracts
    # the tree path against the CURRENT bot position and CURRENT target.
    # Every periodic, spill, blocked-ahead, deadlock and reservation-ahead
    # replan for the SAME target reuses those SAME coefficients.
    def replan(self, reason):
        coeffs = self.adaptive_coeffs
        cong = self.congestion()
        refresh_attributes(cong, self.reserved_cells(), self.blocked)
        active, ranges = normalise_and_weight(coeffs=coeffs, lam=LAMBDA)
        self.mst, build_s = kruskal(active)
        self.m["build_ms"].append(build_s * 1000)
        adj = tree_adjacency(self.mst)
        nodes, attrs = tree_path(adj, self.bot, self.target)
        if nodes is None:
            self.event(f"NO PATH to {self.target} ({reason}) -- target unreachable")
            self.path, self.path_attrs = [], []
            return
        new_cost = sum(a["Wstar"] for a in attrs) if attrs else 0.0

        # --- path-stability guard ------------------------------------------
        # A periodic re-plan only replaces the committed path if it is
        # materially cheaper. Forced reasons (hard block, deadlock, new
        # target, unreachable) always take the new path.
        forced = reason not in ("periodic",)
        if not forced and self.path_attrs and self.path_valid():
            cur_cost = sum(a["Wstar"] for a in self.path_attrs)
            if new_cost > cur_cost * (1.0 - SWITCH_MARGIN):
                self.m["rejected"] += 1
                return
            self.event(f"switch [{reason}]  W* {cur_cost:.3f} -> {new_cost:.3f}"
                       f"  ({(new_cost-cur_cost)/max(cur_cost,1e-9)*100:+.1f}%)"
                       f"  hops={len(attrs)}")
        else:
            self.event(f"replan [{reason}]  edges={len(active)}  hops={len(attrs)}  "
                       f"W*={new_cost:.3f}  build={build_s*1000:.2f}ms")

        self.path, self.path_attrs = nodes, attrs
        self.m["replans"] += 1
        if nodes:
            if reason == "new target":
                self.event(f"[ADAPTIVE] Kruskal path generated:")
                self.event(f"    hops={len(nodes)}")
            preview = " -> ".join(str(n) for n in nodes[:8])
            if len(nodes) > 8:
                preview += " -> ..."
            self.event(f"BOT MOVING: {preview}")

    def repair(self, dead_edge, reason):
        """Local MST repair instead of a full rebuild."""
        new_mst, rep, secs, reeval = local_repair(self.mst, dead_edge)
        self.mst = new_mst
        self.m["repairs"] += 1
        self.m["update_ms"].append(secs * 1000)
        self.m["reeval"].append(reeval)
        rtxt = f"{rep[0]}--{rep[1]}" if rep else "NONE (disconnected)"
        self.event(f"LOCAL REPAIR [{reason}]  cut {dead_edge[0]}--{dead_edge[1]}"
                   f"  ->  {rtxt}  {secs*1000:.2f}ms  reeval={reeval}")
        nodes, attrs = tree_path(tree_adjacency(self.mst), self.bot, self.target)
        if nodes:
            self.path, self.path_attrs = nodes, attrs

    def path_valid(self):
        """The committed path is void if any cell on it is hard-blocked."""
        return not any(n in self.blocked for n in self.path)

    def event(self, msg):
        line = f"  [t={self.step:04d}] {msg}"
        self.log.append(line)
        if not self.silent:
            print(line, flush=True)

    # ---- one grid step -----------------------------------------------------
    def tick(self):
        self.step += 1
        # default: standing still. Only a committed move sets prev_bot apart
        # from bot, so waiting / replanning / arrived frames render static.
        self.prev_bot = self.bot

        if self.step % MOVER_PERIOD == 0:
            for mv in self.movers:
                mv.advance()

        # scheduled pallet spill -> HARD constraint A_e(t) = 0
        if self.step == SPILL_AT_STEP and self.target and len(self.path) > 4:
            cell = self.path[min(3, len(self.path) - 1)]
            self.blocked.add(cell)
            refresh_attributes(self.congestion(), self.reserved_cells(), self.blocked)
            normalise_and_weight(coeffs=self.last_coeffs, lam=LAMBDA)
            dead = next((E for E in self.mst if E[2]["A"] <= 0.0), None)
            self.event(f"!! PALLET SPILL at {cell} -- aisle hard-blocked (A_e=0)")
            if dead is not None:
                self.repair(dead, "spill")
            else:
                self.replan("spill")

        if self.target is None or self.arrived:
            return

        # periodic re-evaluation against the moved congestion field
        if self.step % REPLAN_EVERY == 0:
            self.replan("periodic")

        if len(self.path) < 2:
            if self.bot == self.target:
                self.finish()
            return

        nxt = self.path[1]
        occ = self.occupied_now()

        # HARD: never drive into a blocked cell
        if nxt in self.blocked:
            dead = next((E for E in self.mst
                         if (E[0], E[1]) in ((self.bot, nxt), (nxt, self.bot))), None)
            if dead is not None:
                self.repair(dead, "blocked ahead")
            else:
                self.replan("blocked ahead")
            return

        # SOFT: another robot is sitting on the next cell -> conflict
        if nxt in occ:
            self.m["conflicts"] += 1
            self.waits += 1
            self.m["waits"] += 1
            if self.waits == 1:
                self.event(f"conflict: robot on {nxt}, holding")
            if self.waits >= DEADLOCK_LIMIT:
                self.m["deadlocks"] += 1
                self.event(f"DEADLOCK after {self.waits} waits -- forcing reroute")
                self.waits = 0
                self.replan("deadlock")
            return

        # look ahead for reservations and repenalise if needed
        if any(a["R"] > 0 for a in self.path_attrs[:LOOKAHEAD]):
            self.m["conflicts"] += 1
            self.replan("reservation ahead")
            if len(self.path) < 2:
                return
            nxt = self.path[1]
            if nxt in self.occupied_now() or nxt in self.blocked:
                return

        # ---- commit the move ----------------------------------------------
        at = self.path_attrs[0]
        self.m["distance_m"] += at["D"]
        self.m["energy"] += at["E"]
        self.m["time_s"] += at["T"]
        self.m["composite"] += at["Wstar"]
        self.m["cong_sum"] += at["C"]
        self.m["cong_n"] += 1
        if len(self.trail) >= 2:
            p, q = self.trail[-2], self.trail[-1]
            d1 = (q[0] - p[0], q[1] - p[1])
            d2 = (nxt[0] - q[0], nxt[1] - q[1])
            if d1 != d2:
                self.m["turns"] += 1

        self.bot = nxt
        self.trail.append(nxt)
        self.waits = 0
        self.path = self.path[1:]
        self.path_attrs = self.path_attrs[1:]

        if self.bot == self.target:
            self.finish()

    def finish(self):
        self.arrived = True
        self.prev_bot = self.bot
        self.path, self.path_attrs = [], []
        self.event(f"ARRIVED at {self.target}")
        self.report()

    def capture_comparison_state(self):
        """Snapshot the exact dynamic state at target-click time."""
        return {
            "bot": self.bot,
            "prev_bot": self.prev_bot,
            "step": self.step,
            "blocked": set(self.blocked),
            "mover_indices": [mv.i for mv in self.movers],
        }

    def set_target(self, cell):
        # Read the CURRENT bot position BEFORE the target changes -- this is
        # the (bot, target) pair the fresh ML prediction below will be made
        # for. It is never the original run-start cell once the bot has
        # moved.
        current_bot = self.bot
        self.run_start = current_bot
        self.target = cell   # NEW clicked target
        self.target_id += 1
        self.arrived = False
        self.waits = 0
        self.trail = [self.bot]
        self.m = {k: ([] if isinstance(v, list) else (0 if isinstance(v, int) else 0.0))
                  for k, v in self.m.items()}
        if not self.silent:
            print(f"\n>>> NEW TARGET {cell}   from {current_bot}\n")

        # ---- Section 11: automatic per-target Normal/Enhanced/Adaptive ----
        # comparison. Runs 3 independent, freshly-seeded, SILENT sims for
        # this exact (current_bot -> cell) pair, prints one comparison
        # table + detailed metrics, and appends one CSV row per method.
        # `if not self.silent` is essential here: it is what stops the 3
        # throwaway comparison sims created below (which also call
        # set_target()/set_target_fixed() on themselves) from recursively
        # triggering their own nested comparisons.
        # Predict FIRST from the exact live click-time state. The comparison
        # then reuses this same prediction and an exact snapshot of the live
        # movers/blocked cells, so it cannot evaluate Adaptive on a reset
        # warehouse state.
        self.adaptive_predict("new target")
        comparison_state = self.capture_comparison_state()
        if not self.silent:
            run_target_comparison(
                current_bot, cell, self.target_id,
                state_snapshot=comparison_state,
                adaptive_coeffs=self.adaptive_coeffs
            )

        # Live Adaptive now uses the SAME coefficients. Replanning never
        # calls the ML model again for this target.
        self.replan("new target")

    # ---- fixed-coefficient target set, for Section 11 comparison ----------
    def set_target_fixed(self, cell, coeffs, source_label):
        """
        Same reset/bookkeeping as set_target() above (run_start, target,
        target_id, trail, per-target metrics) and the SAME replan() ->
        normalise_and_weight() -> kruskal() -> tree_path() pipeline --
        but NEVER calls adaptive_predict() / the ML model. Used for the
        Normal and Enhanced legs of the 3-way comparison so those two
        runs are provably unaffected by the Adaptive model.
        """
        current_bot = self.bot
        self.run_start = current_bot
        self.target = cell
        self.target_id += 1
        self.arrived = False
        self.waits = 0
        self.trail = [self.bot]
        self.m = {k: ([] if isinstance(v, list) else (0 if isinstance(v, int) else 0.0))
                  for k, v in self.m.items()}
        if not self.silent:
            print(f"\n>>> NEW TARGET {cell}   from {current_bot}"
                  f"   (fixed coeffs: {source_label}, no ML call)\n")

        self.last_coeffs = coeffs
        self.adaptive_coeffs = coeffs
        self.last_used_model = False
        a, b, g, d, e, z = coeffs
        self.event(f"[{source_label}] fixed coeffs (ML model NOT called):")
        self.event(f"    alpha={a:.3f} beta={b:.3f} gamma={g:.3f} "
                   f"delta={d:.3f} epsilon={e:.3f} zeta={z:.3f}  lambda={LAMBDA:.3f}")

        self.replan("new target")

    # ---- terminal report (Section 10) -------------------------------------
    def report(self):
        # Section 11's throwaway comparison sims run silent -- skip both the
        # verbose terminal block AND export_coeff_history() entirely so they
        # never spam the terminal or overwrite the LIVE sim's coefficient
        # history CSV. Metrics are still read straight off self.m/self by
        # the comparison code, so nothing here affects what gets measured.
        if self.silent:
            return
        m = self.m
        W = 74
        a, b, g, d, e, z = self.adaptive_coeffs
        print("\n" + "=" * W)
        print("  RUN COMPLETE -- ADAPTIVE KRUSKAL METRICS")
        print("=" * W)
        print(f"  start {self.run_start}  ->  target {self.target}"
              f"   grid steps = {self.step}")
        print(f"  adaptive coeffs used for this target"
              f"  (source={'ML model' if self.last_used_model else 'Enhanced fallback'}):")
        print(f"    alpha={a:.3f}  beta={b:.3f}  gamma={g:.3f}  "
              f"delta={d:.3f}  epsilon={e:.3f}  zeta={z:.3f}  lambda={LAMBDA:.3f}")
        print(f"  seed = {RANDOM_SEED}")
        print("\n  -- execution ------------------------------------------")
        print(f"  distance travelled       : {m['distance_m']:.2f} m")
        print(f"  energy consumed          : {m['energy']:.2f} units")
        print(f"  travel time (modelled)   : {m['time_s']:.2f} s")
        print(f"  composite cost sum W*    : {m['composite']:.3f}")
        print(f"  turns                    : {m['turns']}")
        mean_c = m['cong_sum'] / m['cong_n'] if m['cong_n'] else 0.0
        print(f"  mean congestion on path  : {mean_c:.3f}")
        print("\n  -- conflict handling ----------------------------------")
        print(f"  conflicts encountered    : {m['conflicts']}")
        print(f"  wait steps               : {m['waits']}")
        print(f"  deadlocks                : {m['deadlocks']}")
        print("\n  -- graph maintenance ----------------------------------")
        print(f"  path switches accepted   : {m['replans']}")
        print(f"  switches rejected (stable): {m['rejected']}")
        print(f"  local repairs            : {m['repairs']}")
        if m["build_ms"]:
            b = m["build_ms"]
            print(f"  full MST build           : mean {np.mean(b):.2f} ms  "
                  f"(min {min(b):.2f} / max {max(b):.2f})")
        if m["update_ms"]:
            u, rv = m["update_ms"], m["reeval"]
            print(f"  local update time        : mean {np.mean(u):.2f} ms  "
                  f"(min {min(u):.2f} / max {max(u):.2f})")
            print(f"  edges re-evaluated       : mean {np.mean(rv):.1f} "
                  f"of {len(EDGES)} candidates")
            if m["build_ms"]:
                print(f"  repair vs rebuild        : "
                      f"{np.mean(m['build_ms'])/np.mean(u):.2f}x")
        print(f"  hard-blocked cells       : {len(self.blocked)}")
        print("=" * W + "\n")
        self.export_coeff_history()

    def export_coeff_history(self, path="adaptive_coeff_history.csv"):
        """Section 15: one row per Adaptive prediction, for later graphing."""
        if not self.coeff_history:
            return
        try:
            pd.DataFrame(self.coeff_history).to_csv(path, index=False)
            print(f"  adaptive coefficient history written -> {path}"
                  f"  ({len(self.coeff_history)} predictions)")
        except Exception as exc:
            print(f"  [ADAPTIVE] could not write coefficient history ({exc})")


# ============================================================================
#  SECTION 10 -- LIVE VISUALISATION
# ============================================================================

def nearest_free(r, c):
    if (r, c) in FREE:
        return (r, c)
    return min(FREE, key=lambda n: (n[0] - r) ** 2 + (n[1] - c) ** 2)


def run_gui():
    sim = Sim()
    fig, ax = plt.subplots(figsize=(13.5, 8.4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    heat = ax.imshow(sim.congestion(), cmap="inferno", vmin=0, vmax=1,
                     alpha=0.85, origin="upper", interpolation="bilinear",
                     zorder=1)

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if GRID[r, c] == 1:
                ax.add_patch(Rectangle((c - .5, r - .5), 1, 1,
                                       facecolor="#2b3440", edgecolor="#161c24",
                                       lw=.5, zorder=3))

    mst_lc = LineCollection([], colors="#b9c9da", linewidths=.55,
                            alpha=.55, zorder=4)
    ax.add_collection(mst_lc)

    trail_ln, = ax.plot([], [], color="#4fc3f7", lw=1.4, alpha=.55, zorder=5)
    path_ln, = ax.plot([], [], color="#00e676", lw=2.8, zorder=6)
    movers_ln, = ax.plot([], [], "s", color="#2196f3", ms=9, mec="white",
                         mew=.7, zorder=8)
    bot_ln, = ax.plot([], [], "o", color="#ffeb3b", ms=13, mec="black",
                      mew=1.1, zorder=10)
    tgt_ln, = ax.plot([], [], "X", color="#ff1744", ms=16, mec="white",
                      mew=1.2, zorder=9)
    ax.plot(START_CELL[1], START_CELL[0], "o", color="#00e676", ms=10,
            mec="white", zorder=7)

    blocked_patches = []
    hud = ax.text(0.005, 1.015, "", transform=ax.transAxes, fontsize=9.5,
                  color="#e0e0e0", va="bottom", family="monospace")
    ax.set_title("Enhanced Kruskal warehouse  --  click any aisle to send the bot",
                 color="#e0e0e0", fontsize=12, pad=26)
    ax.set_xlim(-.5, GRID_COLS - .5)
    ax.set_ylim(GRID_ROWS - .5, -.5)
    ax.set_xticks([]); ax.set_yticks([])

    state = {"sub": 0}

    def draw_mst():
        mst_lc.set_segments([[(u[1], u[0]), (v[1], v[0])]
                             for u, v, _ in sim.mst])

    def frame(_):
        state["sub"] += 1
        if state["sub"] >= SUBSTEPS:
            state["sub"] = 0
            before = len(sim.mst)
            sim.tick()
            heat.set_data(sim.congestion())
            if sim.mst and (before != len(sim.mst) or sim.step % REPLAN_EVERY == 0):
                draw_mst()
            for cell in sim.blocked:
                if cell not in [p._cell for p in blocked_patches]:
                    p = Rectangle((cell[1] - .5, cell[0] - .5), 1, 1,
                                  facecolor="none", edgecolor="#ff1744",
                                  hatch="///", lw=1.6, zorder=6)
                    p._cell = cell
                    ax.add_patch(p)
                    blocked_patches.append(p)

        # smooth interpolation between grid cells
        f = state["sub"] / SUBSTEPS
        br = sim.prev_bot[0] + (sim.bot[0] - sim.prev_bot[0]) * f
        bc = sim.prev_bot[1] + (sim.bot[1] - sim.prev_bot[1]) * f
        bot_ln.set_data([bc], [br])

        movers_ln.set_data([mv.cell[1] for mv in sim.movers],
                           [mv.cell[0] for mv in sim.movers])
        if sim.path:
            path_ln.set_data([n[1] for n in sim.path], [n[0] for n in sim.path])
        else:
            path_ln.set_data([], [])
        trail_ln.set_data([n[1] for n in sim.trail], [n[0] for n in sim.trail])
        if sim.target:
            tgt_ln.set_data([sim.target[1]], [sim.target[0]])

        m = sim.m
        mean_c = m["cong_sum"] / m["cong_n"] if m["cong_n"] else 0.0
        hud.set_text(
            f"t={sim.step:04d}  pos={sim.bot}  dist={m['distance_m']:6.2f}m  "
            f"E={m['energy']:6.2f}  W*={m['composite']:6.2f}  C={mean_c:.2f}   "
            f"conflicts={m['conflicts']}  waits={m['waits']}  "
            f"deadlocks={m['deadlocks']}  replans={m['replans']}  "
            f"repairs={m['repairs']}")
        return ()

    def on_click(event):
        if event.inaxes is not ax or event.xdata is None:
            return
        sim.set_target(nearest_free(int(round(event.ydata)),
                                    int(round(event.xdata))))
        draw_mst()

    fig.canvas.mpl_connect("button_press_event", on_click)
    anim = FuncAnimation(fig, frame, interval=FRAME_MS,
                         blit=False, cache_frame_data=False)
    fig._anim = anim   # keep a reference alive
    print("Click a free aisle cell in the window to send the bot.\n")
    plt.tight_layout()
    plt.show()


def run_headless(max_steps=600):
    sim = Sim()
    sim.set_target(nearest_free(*SCRIPTED_TARGET))
    while not sim.arrived and sim.step < max_steps:
        sim.tick()
    if not sim.arrived:
        print("\n  stopped: step budget exhausted")
        sim.report()


# ============================================================================
#  SECTION 11 -- AUTOMATIC PER-TARGET NORMAL vs ENHANCED vs ADAPTIVE
#                COMPARISON
#
#  Every time the LIVE simulation gets a NEW TARGET (via a GUI click, i.e.
#  Sim.set_target()), this section runs 3 INDEPENDENT, freshly-seeded,
#  SILENT Sim instances -- one per routing method -- for that EXACT
#  (current_bot -> clicked_cell) pair, prints one comparison table +
#  detailed metrics, and appends one CSV row per method. It then returns
#  control to set_target(), which continues the LIVE simulation exactly as
#  before (its own real, non-silent Adaptive prediction + replan()).
#
#  Nothing here changes build_grid/Mover/refresh_attributes/normalise_and_
#  weight/kruskal/tree_path/local_repair/tick/Sim -- it only drives them.
#
#  Comparison uses identical initial conditions and deterministic
#  simulation settings; dynamic mover positions may evolve according to
#  each algorithm's own simulation timeline (movers advance on the SAME
#  MOVER_PERIOD cadence inside tick(), exactly like the live simulation --
#  they are not artificially frozen just to make the numbers look equal).
# ============================================================================

TARGET_COMPARISON_MAX_STEPS = 3000
TARGET_COMPARISON_CSV_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "experiment_results", "target_comparison_results.csv")

TARGET_COMPARISON_CSV_COLUMNS = [
    "target_number", "seed", "start_row", "start_col", "target_row", "target_col",
    "method", "grid_steps", "distance_m", "energy", "travel_time_s",
    "composite_w", "turns", "mean_congestion", "conflicts", "wait", "deadlocks",
    "path_switches_accepted", "switches_rejected", "local_repairs",
    "mst_mean_ms", "local_update_ms", "edges_reevaluated", "hard_blocked_cells",
]


def run_scenario(method, start, target, max_steps=TARGET_COMPARISON_MAX_STEPS,
                 state_snapshot=None, adaptive_coeffs=None):
    """Evaluate one method from the exact live-state snapshot."""
    np.random.seed(RANDOM_SEED)
    sim = Sim(silent=True)
    if state_snapshot is None:
        raise RuntimeError("comparison requires a live state snapshot")
    sim.bot = state_snapshot["bot"]
    sim.prev_bot = state_snapshot.get("prev_bot", sim.bot)
    sim.run_start = sim.bot
    sim.step = int(state_snapshot.get("step", 0))
    sim.blocked = set(state_snapshot.get("blocked", set()))
    indices = state_snapshot.get("mover_indices", [])
    if len(indices) != len(sim.movers):
        raise RuntimeError("comparison snapshot mover count mismatch")
    for mv, idx in zip(sim.movers, indices):
        mv.i = int(idx) % len(mv.loop)
    sim.trail = [sim.bot]
    comparison_start_step = sim.step
    sim.comparison_start_step = comparison_start_step
    if method == "normal":
        sim.set_target_fixed(target, NORMAL_COEFFS, "NORMAL KRUSKAL (fixed, distance-only)")
    elif method == "enhanced":
        sim.set_target_fixed(target, ENHANCED_COEFFS, "ENHANCED KRUSKAL (fixed)")
    elif method == "adaptive":
        if adaptive_coeffs is None:
            raise RuntimeError("Adaptive comparison requires the live ML coefficients")
        sim.set_target_fixed(target, tuple(adaptive_coeffs),
                             "ADAPTIVE KRUSKAL (ML coefficients from live click state)")
        sim.last_used_model = True
    else:
        raise ValueError(f"unknown comparison method: {method!r}")
    while not sim.arrived and (sim.step - comparison_start_step) < max_steps:
        sim.tick()
    if not sim.arrived:
        print(f"  [{method.upper()}] comparison run stopped: step budget exhausted ({max_steps} elapsed steps)")
    return sim


def collect_target_metrics(sim, method_label, target_number, start, target):
    """Collect comparison values while distinguishing objectives from outcomes.

    Normal Kruskal is a distance-only optimizer, so the target-comparison
    output intentionally reports only distance for Normal. The simulator
    still computes the other quantities internally; they are represented as
    blank/N-A here because they are not optimization parameters of Normal.
    Enhanced and Adaptive retain the full multi-objective metrics.
    """
    m = sim.m
    mean_c = m["cong_sum"] / m["cong_n"] if m["cong_n"] else 0.0
    mst_mean = float(np.mean(m["build_ms"])) if m["build_ms"] else 0.0
    update_mean = float(np.mean(m["update_ms"])) if m["update_ms"] else 0.0
    reeval_mean = float(np.mean(m["reeval"])) if m["reeval"] else 0.0
    a, b, g, d, e, z = sim.adaptive_coeffs

    if method_label == "Normal":
        reported = {
            "distance_m": m["distance_m"],
            "energy": None,
            "travel_time_s": None,
            "composite_w": None,
            "turns": None,
            "mean_congestion": None,
            "conflicts": None,
            "wait": None,
            "deadlocks": None,
            "path_switches_accepted": None,
            "switches_rejected": None,
            "local_repairs": None,
            "mst_mean_ms": None,
            "local_update_ms": None,
            "edges_reevaluated": None,
            "hard_blocked_cells": None,
        }
    else:
        reported = {
            "distance_m": m["distance_m"],
            "energy": m["energy"],
            "travel_time_s": m["time_s"],
            "composite_w": m["composite"],
            "turns": m["turns"],
            "mean_congestion": mean_c,
            "conflicts": m["conflicts"],
            "wait": m["waits"],
            "deadlocks": m["deadlocks"],
            "path_switches_accepted": m["replans"],
            "switches_rejected": m["rejected"],
            "local_repairs": m["repairs"],
            "mst_mean_ms": mst_mean,
            "local_update_ms": update_mean,
            "edges_reevaluated": reeval_mean,
            "hard_blocked_cells": len(sim.blocked),
        }

    return {
        "target_number": target_number,
        "seed": RANDOM_SEED,
        "start_row": start[0], "start_col": start[1],
        "target_row": target[0], "target_col": target[1],
        "method": method_label,
        "grid_steps": sim.step - getattr(sim, "comparison_start_step", 0),
        **reported,
        "arrived": sim.arrived,
        "alpha": a, "beta": b, "gamma": g, "delta": d, "epsilon": e, "zeta": z,
        "used_ml_model": sim.last_used_model,
    }


def print_target_comparison(target_number, start, target, rows):
    """rows = [normal_metrics, enhanced_metrics, adaptive_metrics] dicts
    from collect_target_metrics(). Compact table + detailed breakdown,
    printed immediately for THIS target only (never batched/deferred)."""
    W = 86

    def fmt(v):
        if v is None:
            return "N/A"
        return f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)

    print("\n" + "=" * W)
    print("TARGET COMPARISON")
    print("=" * W)
    print(f"Target #{target_number}")
    print(f"Start  : {start}")
    print(f"Target : {target}")
    print(f"Seed   : {RANDOM_SEED}\n")

    header = (f"{'Method':<10} {'Distance(m)':>11} {'Energy':>9} "
              f"{'Time(s)':>9} {'W*':>8} {'Turns':>7} {'Conflicts':>10} "
              f"{'Deadlocks':>10}")
    print(header)
    print("-" * W)
    for r in rows:
        print(f"{r['method']:<10} {fmt(r['distance_m']):>11} "
              f"{fmt(r['energy']):>9} {fmt(r['travel_time_s']):>9} "
              f"{fmt(r['composite_w']):>8} {fmt(r['turns']):>7} "
              f"{fmt(r['conflicts']):>10} {fmt(r['deadlocks']):>10}")
    print("-" * W)

    adaptive = next(r for r in rows if r["method"] == "Adaptive")
    print("\nAdaptive coefficients:")
    print(f"alpha={adaptive['alpha']:.3f}")
    print(f"beta={adaptive['beta']:.3f}")
    print(f"gamma={adaptive['gamma']:.3f}")
    print(f"delta={adaptive['delta']:.3f}")
    print(f"epsilon={adaptive['epsilon']:.3f}")
    print(f"zeta={adaptive['zeta']:.3f}")

    print("\nDetailed metrics:\n")
    for r in rows:
        print(f"{r['method']}:")
        print(f"    distance={fmt(r['distance_m'])}")
        print(f"    energy={fmt(r['energy'])}")
        print(f"    travel time={fmt(r['travel_time_s'])}")
        print(f"    W*={fmt(r['composite_w'])}")
        print(f"    turns={r['turns']}")
        print(f"    mean congestion={fmt(r['mean_congestion'])}")
        print(f"    conflicts={r['conflicts']}")
        print(f"    wait={r['wait']}")
        print(f"    deadlocks={r['deadlocks']}")
        print(f"    path switches accepted={r['path_switches_accepted']}")
        print(f"    switches rejected={r['switches_rejected']}")
        print(f"    local repairs={r['local_repairs']}")
        print(f"    MST mean={fmt(r['mst_mean_ms'])}")
        print(f"    local update={fmt(r['local_update_ms'])}")
        print(f"    edges reevaluated={fmt(r['edges_reevaluated'])}")
        print(f"    hard-blocked={r['hard_blocked_cells']}")
        print()

    print("=" * W + "\n")


def append_target_comparison_csv(rows, path=TARGET_COMPARISON_CSV_PATH):
    """Appends -- never overwrites -- one row per method for this target.
    Writes the header only the first time the file is created."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file_is_new = not os.path.isfile(path)
    try:
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TARGET_COMPARISON_CSV_COLUMNS,
                                     extrasaction="ignore")
            if file_is_new:
                writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f"  target comparison appended -> {path}")
    except Exception as exc:
        print(f"  [COMPARISON] could not write CSV ({exc})")


def run_target_comparison(start, target, target_number, state_snapshot=None,
                          adaptive_coeffs=None):
    """Compare all three methods from the same live state and same target."""
    if state_snapshot is None or adaptive_coeffs is None:
        raise RuntimeError("target comparison requires live state and ML coefficients")
    normal_sim = run_scenario("normal", start, target,
                              state_snapshot=state_snapshot, adaptive_coeffs=adaptive_coeffs)
    enhanced_sim = run_scenario("enhanced", start, target,
                                state_snapshot=state_snapshot, adaptive_coeffs=adaptive_coeffs)
    adaptive_sim = run_scenario("adaptive", start, target,
                                state_snapshot=state_snapshot, adaptive_coeffs=adaptive_coeffs)
    rows = [
        collect_target_metrics(normal_sim, "Normal", target_number, start, target),
        collect_target_metrics(enhanced_sim, "Enhanced", target_number, start, target),
        collect_target_metrics(adaptive_sim, "Adaptive", target_number, start, target),
    ]
    print_target_comparison(target_number, start, target, rows)
    append_target_comparison_csv(rows)


if __name__ == "__main__":
    if HEADLESS:
        run_headless()
    else:
        run_gui()
