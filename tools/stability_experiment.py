"""Stability experiment: what does a healthy run look like, and how does a stall show?

Runs a few 1D cases in COMSOL (SofTer.mph is loaded fresh for each case and
never saved) and records, per case:

  * every internal solver step (the solver stores "steps taken by solver"
    instead of the output times), so we get the full time-step distribution,
    including the short steps around switching;
  * COMSOL progress messages, sampled together with wall-clock time;
  * wall time, solver outcome, lowest effluent concentration.

The borderline case gets a stop condition (time step below a limit) so it
cannot run for hours. Results go to softer-agent/experiments/stability/<date-time>/.

Usage (from the softer-agent folder):
    .venv\\Scripts\\python tools\\stability_experiment.py            # cases 1-3
    .venv\\Scripts\\python tools\\stability_experiment.py --no-stall  # healthy cases only
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from softer_agent.comsol import SofTerSession, java_message  # noqa: E402
from softer_agent.config import build_plan, config_from_dict  # noqa: E402

SOL = "sol8"  # solver sequence of Study 2 (1D)

CASES = [
    {"key": "healthy_cv", "config": {"name": "Healthy CV (default)"}},
    {"key": "healthy_cc", "config": {
        "name": "Healthy MCDI CC 5 mA",
        "variant": {"charging": "CC", "switching": "voltage", "membrane": True},
        "parameters": {"c0": "10[mM]", "iCC_0": "5[mA]", "Vupper": "1.0[V]", "Vlower": "0[V]"}}},
    # Borderline: removal rate above supply. R = I/(F*c0*Q) = 2 mA / (F * 2 mM * 0.42 mL/min) ~ 1.5
    {"key": "borderline_cc", "stall": True, "config": {
        "name": "Borderline MCDI CC (R ~ 1.5)",
        "variant": {"charging": "CC", "switching": "voltage", "membrane": True},
        "parameters": {"c0": "2[mM]", "iCC_0": "2[mA]", "Vupper": "1.0[V]", "Vlower": "0[V]",
                       "tMax": "4000[s]"}}},
]
STOP_TIMESTEP = "1e-6"  # [s]; safety net only: healthy runs go down to ~6e-5 s at start-up


STEP_RE = None


def parse_steps(text: str) -> list[tuple[int, float, float]]:
    """(step, time, stepsize) from COMSOL's time-stepping log in the progress file."""
    import re
    global STEP_RE
    STEP_RE = STEP_RE or re.compile(r"\s*(\d+)\s+([-\d.eE+]+)\s+([\d.eE+-]+)\s+(?:out\s+)?\d+\s+\d+\s+\d+")
    rows = []
    for ln in text.splitlines():
        m = STEP_RE.match(ln)
        if m:
            try:
                rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
            except ValueError:
                pass
    return rows


def stall_indicator(rows, small=1.0) -> dict:
    """Length of the current run of consecutive steps below `small` seconds and the
    simulated time it covered; healthy runs stay below ~120 steps / ~11 s."""
    n, span = 0, 0.0
    for _, t, dt in reversed(rows):
        if dt >= small:
            break
        n += 1
        span += dt
    longest, cur = 0, 0
    for _, _, dt in rows:
        cur = cur + 1 if dt < small else 0
        longest = max(longest, cur)
    return {"steps": len(rows), "t": rows[-1][1] if rows else 0.0, "dt": rows[-1][2] if rows else None,
            "current_small_run": n, "current_small_span_s": span, "longest_small_run": longest}


class ProgressWatcher:
    """Samples a progress file every `dt` seconds while COMSOL solves."""

    def __init__(self, path: Path, dt: float = 2.0, verbose: bool = True):
        self.path, self.dt, self.verbose = path, dt, verbose
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        last = None
        while not self._stop.is_set():
            try:
                text = self.path.read_text(encoding="utf-8", errors="replace") if self.path.exists() else ""
            except OSError:
                text = ""
            lines = [ln for ln in text.splitlines() if ln.strip()]
            tail = lines[-1] if lines else ""
            if tail != last:
                ind = stall_indicator(parse_steps(text))
                self.samples.append({"wall_s": round(time.time() - self._t0, 2), "n_lines": len(lines),
                                     "last_line": tail[:300], **ind})
                if self.verbose and ind["steps"]:
                    print(f"    [{time.time() - self._t0:5.0f} s] step {ind['steps']:5d}  t = {ind['t']:8.1f} s  "
                          f"dt = {ind['dt']:.2g} s  run of small steps: {ind['current_small_run']}", flush=True)
                last = tail
            self._stop.wait(self.dt)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)


def enable_progress(path: Path, log) -> bool:
    try:
        import jpype
        ModelUtil = jpype.JClass("com.comsol.model.util.ModelUtil")
        ModelUtil.showProgress(str(path))
        log(f"  progress messages -> {path.name}")
        return True
    except Exception as exc:  # noqa: BLE001
        log(f"  (could not enable progress file: {java_message(exc).splitlines()[0]})")
        return False


def store_all_steps(jm, log) -> bool:
    try:
        jm.sol(SOL).feature("t1").set("tout", "tsteps")
        log(f"  solver stores all internal steps (tout = {jm.sol(SOL).feature('t1').getString('tout')})")
        return True
    except Exception as exc:  # noqa: BLE001
        log(f"  (could not set tout = tsteps: {java_message(exc).splitlines()[0]})")
        return False


def add_stop_condition(jm, log) -> dict:
    """Stop if the internal time step drops below STOP_TIMESTEP. Property names
    are tried in a few spellings; the result records what worked."""
    info = {"requested": f"timestep<{STOP_TIMESTEP}", "ok": False}
    t1 = jm.sol(SOL).feature("t1")
    try:
        tags = [str(x) for x in t1.feature().tags()]
        if "stopxp" not in tags:
            t1.create("stopxp", "StopCondition")
        st = t1.feature("stopxp")
        import jpype
        S = jpype.JArray(jpype.JString)
        # All table columns must have the same length (one row each).
        for name, val in (("stopcondarr", f"timestep<{STOP_TIMESTEP}"), ("stopcondActive", "on"),
                          ("stopconddesc", "Time step collapse (stability experiment)"),
                          ("stopcondterminateon", "true"), ("stopcondwarn", "on")):
            try:
                st.set(name, S([val]))
            except Exception as exc:  # noqa: BLE001
                info.setdefault("set_errors", {})[name] = java_message(exc).splitlines()[0]
        info["values"] = {}
        for name in ("stopcondarr", "stopcondActive", "stopconddesc", "stopcondterminateon", "stopcondwarn",
                     "storestopcondsol"):
            try:
                info["values"][name] = [str(x) for x in st.getStringArray(name)]
            except Exception:  # noqa: BLE001
                try:
                    info["values"][name] = str(st.getString(name))
                except Exception:  # noqa: BLE001
                    pass
        info["ok"] = True
        info["properties"] = sorted(str(p) for p in st.properties())
        log(f"  stop condition: timestep < {STOP_TIMESTEP} s")
    except Exception as exc:  # noqa: BLE001
        info["error"] = java_message(exc).splitlines()[0]
        log(f"  (could not add stop condition: {info['error']})")
    return info


def evaluate(s: SofTerSession, log) -> dict:
    import numpy as np
    ds = s.dataset_label("1d")
    out = {}
    for col, expr, unit in (("t", "t", "s"), ("current_mA", "comp2.current", "mA"),
                            ("c_out_mM", "comp2.c_out", "mM"), ("voltage_V", "comp2.Vtot", None)):
        try:
            v = s.model.evaluate(expr, unit, dataset=ds) if unit else s.model.evaluate(expr, dataset=ds)
            out[col] = np.asarray(v, dtype=float).ravel()
        except Exception as exc:  # noqa: BLE001
            log(f"  (could not evaluate {expr}: {exc.__class__.__name__})")
    return out


def step_statistics(data: dict, window_s: float = 120.0) -> dict:
    import numpy as np
    t = data.get("t")
    if t is None or len(t) < 3:
        return {}
    dt = np.diff(t)
    keep = dt > 0
    tt, dt = t[1:][keep], dt[keep]
    stats = {"n_steps": int(len(dt)), "t_end_s": float(t[-1]),
             "dt_min_s": float(dt.min()), "dt_median_s": float(np.median(dt)),
             "dt_p01_s": float(np.percentile(dt, 1)), "dt_p05_s": float(np.percentile(dt, 5))}
    # switching = sign change of the current; also the start-up at t ~ 0-60 s
    switches = []
    cur = data.get("current_mA")
    if cur is not None and len(cur) == len(t):
        s = np.sign(np.where(np.abs(cur) < 1e-6 * max(1e-12, np.abs(cur).max()), 0, cur))
        for i in range(1, len(s)):
            if s[i] != 0 and s[i - 1] != 0 and s[i] != s[i - 1]:
                switches.append(float(t[i]))
    stats["switch_times_s"] = switches
    near = np.zeros_like(tt, dtype=bool)
    for ts in switches + [0.0]:
        near |= np.abs(tt - ts) < window_s
    if (~near).any():
        stats["dt_min_away_from_switching_s"] = float(dt[~near].min())
    if near.any():
        stats["dt_min_near_switching_s"] = float(dt[near].min())
    if "c_out_mM" in data:
        stats["min_c_out_mM"] = float(np.min(data["c_out_mM"]))
    return stats


def run_case(s: SofTerSession, case: dict, folder: Path, log) -> dict:
    res: dict = {"case": case["key"], "name": case["config"]["name"]}
    log(f"\n=== {case['config']['name']} ===")
    s.client.clear()
    s.model = s.client.load(str(s.model_path))
    s.jm = s.model.java
    plan = build_plan(config_from_dict(case["config"]))
    s.apply(plan)
    res["tout_tsteps"] = store_all_steps(s.jm, log)
    if case.get("stall"):
        res["stop_condition"] = add_stop_condition(s.jm, log)
    prog = folder / f"progress_{case['key']}.txt"
    res["progress_file"] = enable_progress(prog, log)
    t0 = time.time()
    with ProgressWatcher(prog) as watch:
        try:
            s.jm.sol(SOL).runAll()
            res["outcome"] = "finished"
        except Exception as exc:  # noqa: BLE001
            res["outcome"] = "error"
            res["error"] = java_message(exc)[:2000]
            log("  solver error:\n    " + res["error"].replace("\n", "\n    ")[:1500])
    res["wall_s"] = round(time.time() - t0, 1)
    res["progress_samples"] = watch.samples
    try:
        rows = parse_steps(prog.read_text(encoding="utf-8", errors="replace"))
        res["step_log"] = stall_indicator(rows)
        if rows:
            res["step_log"]["dt_min_s"] = min(r[2] for r in rows)
        log(f"  solver log: {len(rows)} steps, longest run of steps < 1 s: {res['step_log']['longest_small_run']}")
    except Exception as exc:  # noqa: BLE001
        res["step_log_error"] = str(exc)
    log(f"  wall time {res['wall_s']} s, {len(watch.samples)} progress updates")
    try:
        data = evaluate(s, log)
        res["steps"] = step_statistics(data)
        import csv
        with (folder / f"steps_{case['key']}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            cols = list(data)
            w.writerow(cols)
            for i in range(min(len(data[c]) for c in cols)):
                w.writerow([f"{data[c][i]:.8g}" for c in cols])
        st = res["steps"]
        log(f"  {st.get('n_steps')} steps to t = {st.get('t_end_s', 0):.0f} s; dt min {st.get('dt_min_s', 0):.3g} s "
            f"(near switching {st.get('dt_min_near_switching_s', float('nan')):.3g} s, elsewhere "
            f"{st.get('dt_min_away_from_switching_s', float('nan')):.3g} s); min c_out {st.get('min_c_out_mM', float('nan')):.3g} mM")
    except Exception as exc:  # noqa: BLE001
        res["evaluate_error"] = java_message(exc)[:500]
        log(f"  (could not evaluate results: {res['evaluate_error'].splitlines()[0]})")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-stall", action="store_true", help="skip the borderline case")
    ap.add_argument("--model", help="path to SofTer.mph")
    ap.add_argument("--only", help="run only this case (healthy_cv, healthy_cc, borderline_cc)")
    args = ap.parse_args()

    folder = ROOT / "experiments" / "stability" / _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    s = SofTerSession(args.model, log=log)
    results = []
    try:
        for case in CASES:
            if case.get("stall") and args.no_stall:
                continue
            if args.only and case["key"] != args.only:
                continue
            results.append(run_case(s, case, folder, log))
            (folder / "results.json").write_text(json.dumps(results, indent=1))
    finally:
        s.close()
        (folder / "log.txt").write_text("\n".join(lines), encoding="utf-8")
    log(f"\nDone. Results in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
