"""Checks the catalog against SofTer.java, without COMSOL.

The Java export is looked for in ../softer-cdi-comsol/model/SofTer.java, or at
the path in the SOFTER_JAVA environment variable. Run with:
    python -m unittest discover -s tests
"""

from __future__ import annotations

import itertools
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from softer_agent.catalog import NODES, PARAMETERS  # noqa: E402
from softer_agent.config import Variant, SimulationConfig, build_plan, ConfigError  # noqa: E402


def _find_java() -> Path | None:
    env = os.environ.get("SOFTER_JAVA")
    candidates = [Path(env)] if env else []
    candidates.append(ROOT.parent / "softer-cdi-comsol" / "model" / "SofTer.java")
    return next((p for p in candidates if p.exists()), None)


JAVA = _find_java()
PATH_RE = r'(model(?:\.[a-zA-Z]+\("[^"]*"\))+)'


@unittest.skipIf(JAVA is None, "SofTer.java not found (set SOFTER_JAVA)")
class TestAgainstJava(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = JAVA.read_text(encoding="utf-8")
        cls.labels = {m.group(1): m.group(2).strip()
                      for m in re.finditer(PATH_RE + r'\s*\.label\("([^"]*)"\)', src)}
        # Last .active(...) call per node wins (exports with history can toggle twice).
        last = {}
        for m in re.finditer(PATH_RE + r'\s*\.active\((true|false)\)', src):
            last[m.group(1)] = m.group(2)
        cls.inactive = {path for path, state in last.items() if state == "false"}
        # Nodes created in the export: parent.create("tag", ...) -> parent.feature("tag") etc.
        cls.created = set()
        for m in re.finditer(PATH_RE + r'\.create\("([^"]+)", "[^"]+"', src):
            parent, tag = m.group(1), m.group(2)
            last = re.findall(r'\.([a-zA-Z]+)\("[^"]*"\)$', parent)
            kind = {"physics": "feature", "feature": "feature"}.get(last[0] if last else "", "feature")
            cls.created.add(f'{parent}.{kind}("{tag}")')
        cls.probenames = {m.group(1): m.group(2)
                          for m in re.finditer(PATH_RE + r'\.set\("probename", "([^"]*)"\)', src)}
        cls.params = {}
        for m in re.finditer(r'model\.param\((?:"(par\d+)")?\)\s*\.set\("([^"]+)", "([^"]*)"', src):
            cls.params[m.group(2)] = (m.group(1) or "default", m.group(3))

    def test_every_node_exists_with_expected_label(self):
        for comp, nodes in NODES.items():
            for key, node in nodes.items():
                with self.subTest(comp=comp, key=key):
                    if node.default_label and node.java() not in self.labels:
                        self.assertIn(node.java(), self.created, f"{node.java()} not created in SofTer.java")
                        continue
                    self.assertIn(node.java(), self.labels, f"{node.java()} not in SofTer.java")
                    self.assertTrue(node.matches(self.labels[node.java()]),
                                    f"label is '{self.labels[node.java()]}'")

    def test_default_config_reproduces_saved_model(self):
        for comp in NODES:
            plan = build_plan(SimulationConfig(name="t", component=comp))
            for key, node, active in plan.switches:
                with self.subTest(comp=comp, key=key):
                    saved_active = node.java() not in self.inactive
                    self.assertEqual(active, saved_active)

    def test_parameters_match_model(self):
        for name, p in PARAMETERS.items():
            with self.subTest(name=name):
                self.assertIn(name, self.params)
                group, default = self.params[name]
                self.assertEqual(group, p.group)
                self.assertEqual(default, p.default)
        self.assertEqual(set(self.params) - set(PARAMETERS), set(), "model has parameters missing from catalog")

    def test_no_duplicate_probe_names_in_any_variant(self):
        """Two active probes with the same name make COMSOL fail (e.g. c_out)."""
        for comp in NODES:
            for flags in itertools.product([False, True], repeat=4):
                v = Variant(membrane=flags[0], intercalation=flags[1], fcdi=flags[2], flow_through=flags[3])
                params = {"volFlow_fcdi": "volFlow/100"} if v.fcdi else {}
                if comp == "2d" and (v.fcdi or v.flow_through):
                    continue
                plan = build_plan(SimulationConfig(name="t", component=comp, variant=v, parameters=params))
                state = {node.java(): active for _, node, active in plan.switches}
                comp_tag = NODES[comp]["cv"].path[0][1]
                active_names = []
                for path, name in self.probenames.items():
                    if f'component("{comp_tag}")' not in path:
                        continue
                    on = state.get(path, path not in self.inactive)
                    if on:
                        active_names.append(name)
                with self.subTest(comp=comp, variant=v.describe()):
                    dupes = {n for n in active_names if active_names.count(n) > 1}
                    self.assertEqual(dupes, set())


class TestValidation(unittest.TestCase):
    def test_unknown_parameter_suggests(self):
        with self.assertRaises(ConfigError) as cm:
            build_plan(SimulationConfig(name="t", parameters={"vExt_0": "1[V]"}))
        self.assertIn("Vext_0", str(cm.exception))

    def test_fcdi_needs_flow(self):
        with self.assertRaises(ConfigError):
            build_plan(SimulationConfig(name="t", variant=Variant(fcdi=True)))
        build_plan(SimulationConfig(name="t", variant=Variant(fcdi=True),
                                    parameters={"volFlow_fcdi": "volFlow/100"}))

    def test_flow_through_sets_switch(self):
        plan = build_plan(SimulationConfig(name="t", variant=Variant(flow_through=True)))
        self.assertEqual(plan.parameters["isFlowThrough"], "1")

    def test_2d_supported_without_fcdi_and_flow_through(self):
        plan = build_plan(SimulationConfig(name="t", component="2d", variant=Variant(membrane=True, charging="CC")))
        keys = {k for k, _, _ in plan.switches}
        self.assertIn("membrane_cathode", keys)
        for flag in ("fcdi", "flow_through"):
            with self.subTest(flag=flag):
                with self.assertRaises(ConfigError) as cm:
                    build_plan(SimulationConfig(name="t", component="2d", variant=Variant(**{flag: True}),
                                                parameters={"volFlow_fcdi": "volFlow/100"} if flag == "fcdi" else {}))
                self.assertIn("2D", str(cm.exception))

    def test_examples_are_valid(self):
        from softer_agent.config import load_config
        for f in sorted((ROOT / "examples").glob("*.toml")):
            with self.subTest(example=f.name):
                build_plan(load_config(f))


if __name__ == "__main__":
    unittest.main()
