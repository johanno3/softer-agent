"""Pre-check and watchdog, tested against values and real COMSOL step logs (2026-12-01)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from softer_agent.config import build_plan, config_from_dict  # noqa: E402
from softer_agent.stability import (assess, evaluate_parameters, parse_steps,  # noqa: E402
                                    unit_factor)

LOGS = json.loads((ROOT / "tests" / "data" / "step_logs.json").read_text())


def level(cfg: dict, check: str) -> str:
    plan = build_plan(config_from_dict(cfg))
    return next(c["level"] for _, cs in plan.stability for c in cs if c["check"] == check)


class TestEvaluator(unittest.TestCase):
    def test_units(self):
        self.assertAlmostEqual(unit_factor("L/min"), 1e-3 / 60)
        self.assertAlmostEqual(unit_factor("m^2/s"), 1.0)
        self.assertAlmostEqual(unit_factor("cm^2/s"), 1e-4)
        self.assertAlmostEqual(unit_factor("F/g"), 1e3)
        self.assertAlmostEqual(unit_factor("1/m"), 1.0)

    def test_model_defaults(self):
        v = evaluate_parameters()
        self.assertEqual(v.pop("_failed"), {})
        self.assertAlmostEqual(v["C"], 20.01 * 1.42, places=6)        # F (cell)
        self.assertAlmostEqual(v["volFlow"], 0.42e-6 / 60)           # m^3/s
        self.assertAlmostEqual(v["tMax"], 2 * 7500 - 2)
        self.assertAlmostEqual(v["iCC_0"], 2 * 28.4142 * 0.6 / 7500, places=9)

    def test_override_and_unknown(self):
        v = evaluate_parameters({"c0": "10[mM]", "Rc": "foo*2"})
        failed = v.pop("_failed")
        self.assertEqual(v["c0"], 10.0)
        self.assertIn("Rc", failed)


class TestPrecheck(unittest.TestCase):
    MCDI = {"variant": {"charging": "CC", "switching": "voltage", "membrane": True}}

    def test_levels(self):
        self.assertEqual(level({"name": "d"}, "CV capacity vs supply"), "info")
        sweep = {"name": "s", "parameters": {"c0": "0.5[mM]"}}
        self.assertEqual(level(sweep, "CV capacity vs supply"), "info")  # CV never stalls (calibrated)
        ok = {**self.MCDI, "name": "a", "parameters": {"c0": "10[mM]", "iCC_0": "5[mA]"}}
        bad = {**self.MCDI, "name": "b", "parameters": {"c0": "2[mM]", "iCC_0": "2[mA]"}}
        self.assertEqual(level(ok, "CC removal vs supply"), "ok")          # R = 0.74, ran fine
        self.assertEqual(level(bad, "CC removal vs supply"), "critical")   # R = 1.48, stalled
        self.assertEqual(level({"name": "c", "variant": {"charging": "CC"}}, "CC overcharge"), "warning")

    def test_plan_text(self):
        plan = build_plan(config_from_dict({**self.MCDI, "name": "b",
                                            "parameters": {"c0": "2[mM]", "iCC_0": "2[mA]"}}))
        self.assertIn("LIKELY TO STALL", plan.summary())


def replay(lines: list[str], wall_per_step: float, wall_t=None):
    """Feed a step log to assess() as if it arrived during a run."""
    rows = parse_steps("\n".join(lines))
    history, flagged_at = [], None
    if wall_t:  # real (wall, t) samples from the experiment
        for w, t in wall_t:
            k = sum(1 for r in rows if r[1] <= t)
            history.append((w, t))
            info = assess(rows[:max(k, 1)], history, w)
            if info["stalled"] and flagged_at is None:
                flagged_at = (w, info)
        return flagged_at
    for i in range(1, len(rows) + 1):
        w = i * wall_per_step
        history.append((w, rows[i - 1][1]))
        info = assess(rows[:i], history, w)
        if info["stalled"] and flagged_at is None:
            flagged_at = (w, info)
    return flagged_at


class TestWatchdog(unittest.TestCase):
    def test_healthy_runs_never_flagged(self):
        for key, wall in (("healthy_cv", 10 / 295), ("healthy_cc", 15 / 412)):
            with self.subTest(case=key):
                self.assertGreater(len(parse_steps("\n".join(LOGS[key]))), 250)
                self.assertIsNone(replay(LOGS[key], wall))
                # even if the computer were 50x slower
                self.assertIsNone(replay(LOGS[key], 50 * wall))

    def test_stalled_run_flagged_early(self):
        flagged = replay(LOGS["borderline_cc"], 0, wall_t=LOGS["borderline_wall_t"])
        self.assertIsNotNone(flagged)
        wall, info = flagged
        self.assertLess(wall, 120)                     # within 2 minutes of computing
        self.assertLess(info["t"], 200)                 # stuck around t = 189 s
        self.assertIn("consecutive time steps", info["stall_reason"])



class TestStabilizationSummary(unittest.TestCase):
    def test_sweep_like_case(self):
        import numpy as np
        from softer_agent.stability import stabilization_summary
        t = np.linspace(0, 15000, 1001)
        c = np.where((t > 700) & (t < 7400), 0.06, 1.0)   # 3% of a 2 mM feed during charging
        st = stabilization_summary(t, c, 2.0, 0.6, charging=t < 7500)
        self.assertAlmostEqual(st["stabilization_active_s"], 6705, delta=30)
        self.assertGreater(st["stabilization_max_mV"], 100)
        self.assertGreater(st["stabilization_share_of_charging"], 0.85)
        st0 = stabilization_summary(t, np.full_like(t, 1.0), 2.0, 0.6)
        self.assertEqual(st0["stabilization_active_s"], 0)


if __name__ == "__main__":
    unittest.main()


class TestCleanExit(unittest.TestCase):
    MCDI = {"name": "t", "component": "1d",
            "variant": {"charging": "CC", "switching": "voltage", "membrane": True},
            "parameters": {"c0": "5[mM]", "iCC_0": "3.4[mA]", "Vupper": "1[V]", "Vlower": "0[V]"}}
    FAIL = ("Repeated error test failures. May have reached a singularity.\r\n\r\n"
            "\tTime: 1029.4511028723352 s.\r\n\r\n\tLast time step is not converged.")

    def test_hold_only_for_cc_voltage_1d(self):
        from softer_agent.stability import hold_time_s
        self.assertEqual(build_plan(config_from_dict(self.MCDI)).hold, {"run": 30.0})
        self.assertIsNone(build_plan(config_from_dict({"name": "t", "component": "1d"})).hold["run"])
        timed = dict(self.MCDI, variant={"charging": "CC", "switching": "time"})
        self.assertIsNone(build_plan(config_from_dict(timed)).hold["run"])
        # Short ideal half-cycle C*dV/I -> the hold shrinks to 2% of it.
        fast = dict(self.MCDI, parameters={**self.MCDI["parameters"], "C": "0.5[F]"})
        self.assertAlmostEqual(hold_time_s(config_from_dict(fast), fast["parameters"]),
                               round(0.02 * 0.5 * 1.0 / 3.4e-3, 1))
        self.assertIn("Switching guard", build_plan(config_from_dict(self.MCDI)).summary())

    def test_failure_explanation(self):
        from softer_agent.stability import explain_failure, failure_time
        plan = build_plan(config_from_dict(self.MCDI))
        self.assertAlmostEqual(failure_time(self.FAIL), 1029.4511028723352)
        text = explain_failure(self.FAIL, plan.checks_for("run"), membrane=True)
        self.assertIn("limiting current", text)
        self.assertIn("t = 1029 s", text)
        self.assertIn("ran out of ions", text)
        self.assertIn("without converging", explain_failure(self.FAIL, [], membrane=False))
        self.assertIn("setup problem", explain_failure("Undefined variable Vi0N", []))

    def test_window_stop_explanation(self):
        from softer_agent.stability import window_stop_explanation
        plan = build_plan(config_from_dict(self.MCDI))
        text = window_stop_explanation(515.0, plan.checks_for("run"), membrane=True)
        for part in ("t = 515 s", "switching window", "2*I*R", "spacer", "R = 1.01", "kept"):
            self.assertIn(part, text)

    def test_auto_stop(self):
        from softer_agent.stability import auto_stop_reason
        crit = [{"level": "critical", "check": "CC removal vs supply", "value": 1.01}]
        self.assertIsNone(auto_stop_reason(120, crit))
        self.assertIsNotNone(auto_stop_reason(200, crit))
        self.assertIsNone(auto_stop_reason(200, []))
        self.assertIsNotNone(auto_stop_reason(650, []))


class TestMultiIonMembrane(unittest.TestCase):
    def test_k_only_supply_and_warning(self):
        cfg = {"name": "t", "component": "multi_ion",
               "variant": {"charging": "CC", "switching": "voltage", "membrane": True},
               "parameters": {"c0": "5[mM]", "c0_Ca": "2.5[mM]", "iCC_0": "4.0[mA]"}}
        plan = build_plan(config_from_dict(cfg))
        cc = next(c for c in plan.checks_for("run") if c["check"] == "CC removal vs supply")
        self.assertAlmostEqual(cc["value"], 4.0e-3 / (96485.33212 * 5 * 7e-9), places=3)  # K feed only
        self.assertEqual(cc["level"], "critical")
        self.assertTrue(any("passes K+ only" in w for w in plan.warnings))
        # Without membranes the Ca feed counts too (10 mM of cation charge).
        cfg["variant"] = {"charging": "CC", "switching": "voltage"}
        plan = build_plan(config_from_dict(cfg))
        cc = next(c for c in plan.checks_for("run") if c["check"] == "CC removal vs supply")
        self.assertAlmostEqual(cc["value"], 4.0e-3 / (96485.33212 * 10 * 7e-9), places=3)
        self.assertFalse(any("passes K+ only" in w for w in plan.warnings))
