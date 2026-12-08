"""Offline tests of the MCP server (no COMSOL): protocol, validation, background runs."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TMP = tempfile.mkdtemp()
os.environ["SOFTER_RUNS_DIR"] = TMP

from softer_agent import mcp_server as srv  # noqa: E402

FAKE_RUN = r"""
import json, sys, pathlib, time
cfg = json.load(open(sys.argv[1]))
out = pathlib.Path(cfg["output"]["folder"]); out.mkdir(parents=True, exist_ok=True)
print("Solving Study 2 [run with 1D]...", flush=True)
time.sleep(0.3)
print("  done in 1 s.", flush=True)
(out / "summary.json").write_text(json.dumps({"metrics": {"SAC_mg_per_g": 5.1}}))
print("Results written to", out, flush=True)
"""


def call(method, params=None, mid=1):
    return srv.handle({"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}})


def tool(name, **args):
    r = call("tools/call", {"name": name, "arguments": args})["result"]
    return r["isError"], "\n".join(c.get("text", "") for c in r["content"] if c["type"] == "text"), r


class TestProtocol(unittest.TestCase):
    def test_initialize_and_list(self):
        r = call("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}})["result"]
        self.assertEqual(r["protocolVersion"], "2025-03-26")
        self.assertIn("tools", r["capabilities"])
        self.assertIsNone(srv.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        names = [t["name"] for t in call("tools/list")["result"]["tools"]]
        self.assertEqual(names, ["describe_model", "check_simulation", "run_simulation", "cancel_simulation",
                                 "simulation_status"])
        json.dumps(call("tools/list"))  # schemas must be JSON-serializable

    def test_unknown_method(self):
        self.assertEqual(call("foo/bar")["error"]["code"], -32601)

    def test_serve_roundtrip(self):
        inp = io.BytesIO(b'{"jsonrpc":"2.0","id":7,"method":"ping"}\n'
                         b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        out = io.BytesIO()
        srv.serve(inp, out)
        lines = out.getvalue().decode().strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0]), {"jsonrpc": "2.0", "id": 7, "result": {}})


class TestTools(unittest.TestCase):
    def test_describe(self):
        err, text, _ = tool("describe_model")
        self.assertFalse(err)
        self.assertIn("mu_att_K", text)
        self.assertIn("ion starvation", text)

    def test_check_invalid(self):
        err, text, _ = tool("check_simulation", config={"name": "x", "parameters": {"muattK": 2}})
        self.assertTrue(err)
        self.assertIn("mu_att_K", text)

    def test_check_too_many_runs(self):
        err, text, _ = tool("check_simulation", config={
            "name": "x", "sweep": {"parameter": "c0", "values": [str(i) + "[mM]" for i in range(1, 9)]}})
        self.assertTrue(err)

    def test_check_run_status(self):
        err, text, _ = tool("check_simulation", config={
            "name": "MCDI test", "variant": {"membrane": True}, "parameters": {"c0": "10[mM]"}})
        self.assertFalse(err, text)
        cid = text.split("config_id: ")[1].split()[0]
        self.assertIn("Membrane Anode", text)
        err, text, _ = tool("simulation_status", config_id=cid)
        self.assertIn("Not started", text)

        srv.RUNNER.command = lambda folder: [sys.executable, "-c", FAKE_RUN, str(folder / "run_config.json")]
        err, text, _ = tool("run_simulation", config_id=cid)
        self.assertFalse(err, text)
        err, text, _ = tool("run_simulation", config_id=cid)  # cannot start twice
        self.assertTrue(err)
        for _ in range(300):
            err, text, r = tool("simulation_status", config_id=cid)
            if text.startswith("Status: finished"):
                break
            time.sleep(0.1)
        self.assertIn("Status: finished.", text)
        self.assertIn("SAC_mg_per_g", text)
        saved = json.loads((Path(TMP) / cid / "run_config.json").read_text())
        self.assertEqual(saved["parameters"], {"c0": "10[mM]"})

    def test_cancel(self):
        err, text, _ = tool("check_simulation", config={"name": "Cancel test"})
        cid = text.split("config_id: ")[1].split()[0]
        srv.RUNNER.command = lambda folder: [sys.executable, "-c", "import time; print('Solving', flush=True); time.sleep(60)"]
        err, text, _ = tool("run_simulation", config_id=cid)
        self.assertFalse(err, text)
        time.sleep(1)
        err, text, _ = tool("cancel_simulation", config_id=cid)
        self.assertFalse(err, text)
        self.assertIn("Cancelled", text)
        err, text, _ = tool("simulation_status", config_id=cid)
        self.assertIn("Status: cancelled", text)

    def test_unknown_id(self):
        err, _, _ = tool("run_simulation", config_id="nope")
        self.assertTrue(err)


if __name__ == "__main__":
    unittest.main()
