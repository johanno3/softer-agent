"""Talking to COMSOL through MPh.

Only this module needs COMSOL and the `mph` package. It opens SofTer.mph,
applies a plan (node switches + parameters), runs the 1D study and pulls the
results out as numpy arrays. The .mph file on disk is never overwritten.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from .catalog import COMPONENTS, NODES, OUTPUTS, PARAMETERS, SOC_OUTPUTS, STUDY_LABELS, Node
from .config import Plan

Log = Callable[[str], None]


class SofTerError(RuntimeError):
    pass


def java_message(exc: BaseException) -> str:
    """Full text of a (Java) exception, including its causes and COMSOL messages."""
    parts: list[str] = []
    seen: set[int] = set()
    e: BaseException | None = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        text = str(e).strip()
        try:  # JPype exceptions carry the Java message separately
            jmsg = e.getMessage()  # type: ignore[attr-defined]
            if jmsg and str(jmsg).strip() not in text:
                text = (text + "\n" + str(jmsg).strip()).strip()
        except Exception:  # noqa: BLE001
            pass
        if text and not any(text in p for p in parts):
            parts.append(text)
        e = e.__cause__ or e.__context__
    return "\n".join(parts) or repr(exc)


def _jarr(items: list[str]):
    """Java String[] (plain list in tests)."""
    try:
        import jpype
        return jpype.JArray(jpype.JString)(items)
    except ImportError:
        return list(items)


def _strings(feat, name: str) -> list[str]:
    """A string-array property as a flat list (works for String[] and n x 1 String[][])."""
    try:
        return [str(x) for x in feat.getStringArray(name)]
    except Exception:  # noqa: BLE001
        return [str(x) for row in feat.getStringMatrix(name) for x in row]


def default_model_path() -> Path:
    """SofTer/softer-cdi-comsol/model/SofTer.mph next to this package's folder."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "softer-cdi-comsol" / "model" / "SofTer.mph"
        if candidate.exists():
            return candidate
    return Path("SofTer.mph")


class _StepWatcher:
    """Follows COMSOL's progress file during a solve (JPype releases the GIL
    while Java runs, so this thread keeps running)."""

    def __init__(self, path: Path, t_end: float | None, callback, log: Log, every: float = 3.0):
        import threading
        self.path, self.t_end, self.callback, self.log, self.every = path, t_end, callback, log, every
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.history: list[tuple[float, float | None]] = []
        self.last: dict = {}
        self._warned = False

    def start(self):
        self._t0 = time.time()
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self):
        from .stability import assess, parse_steps
        while not self._stop.wait(self.every):
            try:
                text = self.path.read_text(encoding="utf-8", errors="replace") if self.path.exists() else ""
                rows = parse_steps(text)
                wall = time.time() - self._t0
                self.history.append((wall, rows[-1][1] if rows else None))
                info = assess(rows, self.history, wall, self.t_end)
                self.last = info
                if info.get("stalled") and not self._warned:
                    self._warned = True
                    self.log(f"  WARNING: solver appears stuck at t = {info.get('t', 0):.1f} s: {info['stall_reason']}")
                if self.callback:
                    self.callback(info)
            except Exception:  # noqa: BLE001 - monitoring must never break the solve
                pass


class SofTerSession:
    """One COMSOL client with SofTer.mph loaded."""

    def __init__(self, model_path: str | Path | None = None, cores: int | None = None,
                 version: str | None = None, log: Log = print, session: str = "client-server"):
        try:
            import mph  # noqa: F401
        except ImportError as exc:  # pragma: no cover - needs COMSOL machine
            raise SofTerError("The 'mph' package is not installed. Run: pip install mph") from exc
        import mph

        self.log = log
        self.model_path = Path(model_path) if model_path else default_model_path()
        if not self.model_path.exists():
            raise SofTerError(f"Model file not found: {self.model_path}\n"
                              "Pass --model with the path to SofTer.mph.")
        # "client-server" runs COMSOL in its own server process, which avoids
        # native-library (UnsatisfiedLinkError) problems of the stand-alone
        # mode on Windows. "stand-alone" is slightly faster when it works.
        mph.option("session", session)
        log(f"Starting COMSOL ({session}; this takes 10-60 s)...")
        t0 = time.time()
        kwargs: dict[str, Any] = {}
        if cores:
            kwargs["cores"] = cores
        if version:
            kwargs["version"] = version
        self.client = mph.start(**kwargs)
        log(f"  COMSOL {self.client.version} ready ({time.time() - t0:.0f} s).")
        log(f"Loading {self.model_path.name}...")
        self.model = self.client.load(str(self.model_path))
        self.jm = self.model.java

    # --- low-level helpers ------------------------------------------------

    def node(self, node: Node):
        obj = self.jm
        for method, tag in node.path:
            obj = getattr(obj, method)(tag)
        return obj

    def check_node(self, node: Node) -> tuple[bool, str]:
        """Return (ok, actual label)."""
        try:
            actual = str(self.node(node).label()).strip()
        except Exception as exc:  # noqa: BLE001 - surface any Java error
            return False, f"<missing: {exc.__class__.__name__}>"
        return node.matches(actual), actual

    def is_active(self, node: Node) -> bool | None:
        try:
            return bool(self.node(node).isActive())
        except Exception:  # noqa: BLE001
            return None

    def _param_group(self, name: str):
        group = PARAMETERS[name].group if name in PARAMETERS else "default"
        try:
            names = [str(x) for x in (self.jm.param() if group == "default" else self.jm.param(group)).varnames()]
            if name in names:
                return self.jm.param() if group == "default" else self.jm.param(group)
        except Exception:  # noqa: BLE001
            pass
        # Fallback: search every group.
        for tag in [str(t) for t in self.jm.param().group().tags()]:
            grp = self.jm.param(tag)
            if name in [str(x) for x in grp.varnames()]:
                return grp
        raise SofTerError(f"Parameter '{name}' not found in the model.")

    def set_parameter(self, name: str, value: str) -> None:
        self._param_group(name).set(name, value)

    def get_parameter(self, name: str) -> str:
        return str(self._param_group(name).get(name))

    def evaluate_parameter(self, name: str) -> float:
        """Numeric value in SI units."""
        return float(self.jm.param().evaluate(name))

    # --- plan --------------------------------------------------------------

    def verify(self, component: str) -> list[str]:
        """Check that every node the tool may switch exists with the expected label."""
        problems = []
        for key, node in NODES[component].items():
            ok, actual = self.check_node(node)
            if not ok:
                problems.append(f"{key}: expected label '{node.labels()[0]}' at {node.java()}, found '{actual}'")
        return problems

    def apply(self, plan: Plan, extra: dict[str, str] | None = None) -> None:
        problems = self.verify(plan.config.component)
        if problems:
            raise SofTerError("SofTer.mph does not match this version of softer-agent:\n  "
                              + "\n  ".join(problems))
        # Only touch nodes whose state must change: COMSOL can drop domain
        # selections when features are disabled and re-enabled.
        changes = [(key, node, active) for key, node, active in plan.switches
                   if self.is_active(node) != bool(active)]
        if changes:
            before = self.snapshot_selections(plan.config.component)
            for key, node, active in changes:
                self.log(f"  {'enable ' if active else 'disable'} {node.labels()[0]}")
                self.node(node).active(bool(active))
            self.restore_selections(before)
        for name, value in {**plan.parameters, **(extra or {})}.items():
            self.set_parameter(name, value)

    # --- switching guard (hold time) ---------------------------------------

    HOLD_EVENTS = {"1d": ("comp2", "ev2"), "multi_ion": ("comp3", "ev3"), "2d": ("comp1", "ev")}

    CA_FLUX = "P_Ca_mem*(up(cCa)-down(cCa)*exp(zCa*(down(phil)-up(phil))/V_T))"

    def enable_multi_cation_membrane(self, component: str) -> bool:
        """Multi-ion MCDI: COMSOL's thin ion-exchange membrane carries one species, so the
        cathode membrane (carrier K) blocks Ca2+. Add Ca transfer across that membrane point
        (in memory only) as a weak contribution between its two sides,
            J = P*(up(cCa) - down(cCa)*exp(zCa*(down(phil)-up(phil))/V_T)),  P = D_Ca/Lmem,
        zero at Boltzmann equilibrium across the membrane potential jump, plus the charge it
        carries in the electrolyte-potential equation. Tested 2026-12-08: charge-conserving
        (K + 2 Ca = Cl, CE ~1), independent of P for 0.1-10x, and with trace Ca identical to
        the K-only membrane and to the 1D single-salt MCDI result."""
        if component != "multi_ion":
            return False
        try:
            tcd = self.jm.component("comp3").physics("tcd3")
            # Model updated (Dec 2026) already has the node: just make sure it is on.
            for t in [str(x) for x in tcd.feature().tags()]:
                f = tcd.feature(t)
                try:
                    if str(f.getType()) == "WeakContribution" and "P_Ca_mem" in str(f.getString("weakExpression")):
                        f.active(True)
                        return True
                except Exception:  # noqa: BLE001
                    continue
            point = [int(x) for x in tcd.feature("tel2").selection().entities()]
            self.jm.param().set("P_Ca_mem", "D_Ca/Lmem", "Ca permeance of the cathode membrane (softer-agent)")
            tag = "softer_ca_transfer"
            if tag not in [str(t) for t in tcd.feature().tags()]:
                tcd.create(tag, "WeakContribution", 0)
            w = tcd.feature(tag)
            w.label("Ca transfer across cathode membrane (softer-agent)")
            try:
                import jpype
                w.selection().set(jpype.JArray(jpype.JInt)(point))
            except ImportError:
                w.selection().set(point)
            j = self.CA_FLUX
            w.set("weakExpression", f"(down(test(cCa))-up(test(cCa)))*({j})"
                                    f"+zCa*F_const*(down(test(phil))-up(test(phil)))*({j})")
            w.active(True)
            return True
        except Exception as exc:  # noqa: BLE001
            self.log(f"  (multi-cation membrane not applied: {java_message(exc).splitlines()[0]})")
            return False

    def remove_double_layer_stabilization(self, component: str) -> bool:
        """1D: remove the term +/-Vstab*step_int(0.05*c/c0) from the double-layer reactions (in
        memory only). Tests 2026-12-08: no improvement in any case (results within ~2.5 %, runs as
        fast or faster without it). Vstab stays in the intercalation equations (soc bounds)."""
        if component != "1d":
            return False
        import re
        pat = re.compile(r"\s*[+-]\s*Vstab\s*\*\s*step_int\(\s*0\.1/2\s*\*\s*c(?:Cl|K)\s*/\s*c0\s*\)")
        pce = self.jm.component("comp2").physics("tcd2").feature("pce1")
        changed = 0
        for tag in ("per2", "per3", "per5", "per6"):
            try:
                f = pce.feature(tag)
            except Exception:  # noqa: BLE001
                continue
            for prop in ("Eeq", "Eeq_ref"):
                try:
                    old = str(f.getString(prop))
                except Exception:  # noqa: BLE001
                    continue
                new = pat.sub("", old)
                if new != old:
                    f.set(prop, new)
                    changed += 1
        return changed > 0

    RFILM_REL = "(1/k_film)/min(min(cK/c0_K,cCl/c0_Cl),cCa/c0_Ca)*Rc*a*vol"

    def disable_film_resistance(self, component: str) -> bool:
        """Multi-ion: the film resistance scaled with c0/min(cCl,cK,cCa), so a trace species
        inflated it for the whole electrode (5 mM K + 0.01 mM Ca: SAC 1.7 instead of 6.9 mg/g).
        Switching it off broke very dilute feeds (0.2 + 0.1 mM crashed at t = 967 s), and an
        average-concentration form stalled there too, so a single species collapses. It is
        therefore replaced (in memory) by each species relative to its own feed concentration:
        identical to the original at feed concentration, no inflation by a trace species, and
        still throttling where any species is depleted relative to its feed."""
        if component != "multi_ion":
            return False
        try:
            pce = self.jm.component("comp3").physics("tcd3").feature("pce1")
            pce.set("Rfilm", self.RFILM_REL)
            return True
        except Exception as exc:  # noqa: BLE001
            self.log(f"  (film resistance not switched off: {java_message(exc).splitlines()[0]})")
            return False

    def fix_separation_factor(self, component: str) -> bool:
        """Multi-ion: the separation factor `sep` is only updated by Explicit Event 2 (time
        switching). With voltage switching, let Implicit Threshold Upper (end of charging)
        update it the same way (in memory only)."""
        if component != "multi_ion":
            return False
        try:
            ev = self.jm.component("comp3").physics("ev3")
            e2 = ev.feature("expl2")
            names2 = _strings(e2, "reInitName")
            values2 = _strings(e2, "reInitValue")
            if "sep" not in names2:
                return False
            expr = values2[names2.index("sep")]
            f = ev.feature("impl1")
            names = _strings(f, "reInitName")
            values = _strings(f, "reInitValue")
            if "sep" not in names:
                f.set("reInitName", _jarr(names + ["sep"]))
                f.set("reInitValue", _jarr(values + [expr]))
            return True
        except Exception as exc:  # noqa: BLE001
            self.log(f"  (separation factor fix not applied: {java_message(exc).splitlines()[0]})")
            return False

    def set_hold_time(self, component: str, seconds: float | None) -> bool:
        """Hold back the next voltage-triggered switch for `seconds` after a switch.

        Adds (in memory only) a discrete state tsw = time of the last switch and the
        condition (t - tsw) > thold to the implicit threshold events. None or 0 turns
        the guard off (thold = 0). Returns True if the guard is in place.
        """
        if component not in self.HOLD_EVENTS:
            return False
        comp_tag, ev_tag = self.HOLD_EVENTS[component]
        value = f"{seconds:g}[s]" if seconds else "0[s]"
        try:
            names = [str(x) for x in self.jm.param().varnames()]
            if "thold" not in names and not seconds:
                return False
            self.jm.param().set("thold", value, "hold time after a voltage switch (softer-agent)")
            if not seconds:
                try:
                    self.jm.sol(COMPONENTS[component].solution).feature("t1").feature("softer_window").active(False)
                except Exception:  # noqa: BLE001 - not created in this session
                    pass
                return False
            ev = self.jm.component(comp_tag).physics(ev_tag)
            if "softer_hold" not in [str(t) for t in ev.feature().tags()]:
                ev.create("softer_hold", "DiscreteStates")
                ds = ev.feature("softer_hold")
                ds.label("Hold time state (softer-agent)")
                ds.set("dim", _jarr(["tsw"]))
                ds.set("dimInit", _jarr(["-1e6"]))
                ds.set("dimDescr", _jarr(["time of the last voltage switch [s]"]))
            for tag in ("impl1", "impl2"):
                f = ev.feature(tag)
                cond = str(f.getString("condition"))
                if "tsw" not in cond:
                    f.set("condition", f"({cond})&&(t/1[s]-tsw)>thold/1[s]")
                names_ = _strings(f, "reInitName")
                values_ = _strings(f, "reInitValue")
                if "tsw" not in names_:
                    f.set("reInitName", _jarr(names_ + ["tsw"]))
                    f.set("reInitValue", _jarr(values_ + ["t/1[s]"]))
            if self._window_stop(component, comp_tag):
                self.jm.sol(COMPONENTS[component].solution).feature("t1").feature("softer_window").active(True)
            return True
        except Exception as exc:  # noqa: BLE001 - run without the guard rather than not at all
            self.log(f"  (switching guard not applied: {java_message(exc).splitlines()[0]})")
            return False

    WINDOW_MARGIN = "20[mV]"

    def _window_stop(self, component: str, comp_tag: str) -> bool:
        """Solver stop condition: the cell voltage is still outside the switching window
        when the hold time after a switch has passed. Then the I*R jump at a switch alone
        exceeds the window (limiting current), and the run cannot continue meaningfully.
        COMSOL's implicit events would not fire again (no new zero crossing), so without
        this the half-cycle would run away until the solver fails."""
        expr = (f"(t/1[s]-{comp_tag}.tsw>thold/1[s])&&({comp_tag}.Vext<Vlower-{self.WINDOW_MARGIN}"
                f"||{comp_tag}.Vext>Vupper+{self.WINDOW_MARGIN})")
        try:
            t1 = self.jm.sol(COMPONENTS[component].solution).feature("t1")
            if "softer_window" not in [str(x) for x in t1.feature().tags()]:
                t1.create("softer_window", "StopCondition")
            st = t1.feature("softer_window")
            st.label("Switching window stop (softer-agent)")
            for name, val in (("stopcondarr", expr), ("stopcondActive", "on"),
                              ("stopconddesc", "Voltage outside the switching window after the hold time"),
                              ("stopcondterminateon", "true")):
                st.set(name, _jarr([val]))
            st.set("stopcondwarn", "on")
            try:
                st.set("storestopcondsol", "stepafter")
            except Exception:  # noqa: BLE001
                pass
            return True
        except Exception as exc:  # noqa: BLE001
            self.log(f"  (window stop condition not added: {java_message(exc).splitlines()[0]})")
            return False

    # --- selection guard ---------------------------------------------------

    def _features(self, container, path: str):
        """Yield (path, feature) for every feature below a physics interface, recursively."""
        try:
            tags = [str(t) for t in container.feature().tags()]
        except Exception:  # noqa: BLE001 - no sub-features
            return
        for tag in tags:
            feat = container.feature(tag)
            p = f"{path}/{tag}"
            yield p, feat
            yield from self._features(feat, p)

    def _selection_holders(self, component: str):
        comp_tag = COMPONENTS[component].comp
        comp = self.jm.component(comp_tag)
        physics_tags = sorted({n.path[1][1] for n in NODES[component].values() if n.path[1][0] == "physics"})
        for ptag in physics_tags:
            phys = comp.physics(ptag)
            yield f"{comp_tag}/{ptag}", phys
            yield from self._features(phys, f"{comp_tag}/{ptag}")
        for ptag in [str(t) for t in comp.probe().tags()]:
            yield f"{comp_tag}/probe/{ptag}", comp.probe(ptag)

    def snapshot_selections(self, component: str) -> dict[str, tuple[Any, str, tuple[int, ...]]]:
        snap = {}
        for path, obj in self._selection_holders(component):
            try:
                sel = obj.selection()
                named = str(sel.named() or "")
                entities = tuple(int(x) for x in sel.entities())
            except Exception:  # noqa: BLE001 - global feature without selection
                continue
            snap[path] = (obj, named, entities)
        return snap

    def restore_selections(self, before: dict[str, tuple[Any, str, tuple[int, ...]]]) -> None:
        fixed = []
        for path, (obj, named, entities) in before.items():
            try:
                sel = obj.selection()
                now_named = str(sel.named() or "")
                now = tuple(int(x) for x in sel.entities())
            except Exception:  # noqa: BLE001
                continue
            if (now_named, now) == (named, entities):
                continue
            try:
                if named:
                    sel.named(named)
                else:
                    try:
                        import jpype
                        sel.set(jpype.JArray(jpype.JInt)(list(entities)))
                    except ImportError:  # mock / tests
                        sel.set(list(entities))
                fixed.append(f"{path}: {list(now)} -> {list(entities)}")
            except Exception as exc:  # noqa: BLE001
                raise SofTerError(f"COMSOL changed the selection of {path} and it could not be "
                                  f"restored ({exc}).") from exc
        if fixed:
            self.log("  Restored selections that COMSOL changed while switching nodes:")
            for f in fixed:
                self.log(f"    {f}")

    # --- solve + results ---------------------------------------------------

    def enable_progress(self, path: str | Path) -> bool:
        """Ask COMSOL to write progress messages, including the time-stepping log, to a file."""
        try:
            import jpype
            jpype.JClass("com.comsol.model.util.ModelUtil").showProgress(str(path))
            return True
        except Exception as exc:  # noqa: BLE001
            self.log(f"  (progress file not available: {java_message(exc).splitlines()[0]})")
            return False

    def solve(self, component: str, progress_file: str | Path | None = None,
              on_progress: Callable[[dict], None] | None = None) -> float:
        """Run the study. With progress_file, COMSOL's step log is followed in a
        background thread and on_progress gets a stability assessment every ~3 s."""
        study = COMPONENTS[component].study
        self.log(f"Solving {STUDY_LABELS[study]}...")
        t0 = time.time()
        watcher = None
        if progress_file and self.enable_progress(progress_file):
            try:
                t_end = self.evaluate_parameter("tMax")
            except Exception:  # noqa: BLE001
                t_end = None
            watcher = _StepWatcher(Path(progress_file), t_end, on_progress, self.log)
            watcher.start()
        try:
            self.jm.study(study).run()
        except Exception as exc:  # noqa: BLE001
            raise SofTerError("COMSOL could not solve the study:\n" + java_message(exc)) from exc
        finally:
            if watcher:
                watcher.stop()
        dt = time.time() - t0
        self.log(f"  done in {dt:.0f} s.")
        return dt

    def dataset_label(self, component: str) -> str:
        comp = COMPONENTS[component]
        tags = [str(t) for t in self.jm.result().dataset().tags()]
        for tag in tags:
            ds = self.jm.result().dataset(tag)
            try:
                if str(ds.getString("solution")) == comp.solution:
                    return str(ds.label())
            except Exception:  # noqa: BLE001 - not a solution dataset
                continue
        study_label = STUDY_LABELS[comp.study]
        for tag in tags:
            label = str(self.jm.result().dataset(tag).label())
            if label.startswith(study_label):
                return label
        raise SofTerError(f"No dataset found for {study_label} (solution {comp.solution}).")

    def _results_dataset(self, component: str) -> str:
        """Label of a Solution dataset pinned to this component's solution and component.
        The model's own datasets can belong to another component, and MPh does not find
        every label (2D: 'Solution 9 (1)'), so a dedicated one is (re)created."""
        comp = COMPONENTS[component]
        tag, label = "softer_results", f"softer results {component}"
        dsets = self.jm.result().dataset()
        try:
            if tag in [str(t) for t in dsets.tags()]:
                dsets.remove(tag)
            ds = dsets.create(tag, "Solution")
            ds.set("solution", comp.solution)
            ds.set("comp", comp.comp)
            ds.label(label)
            return label
        except Exception as exc:  # noqa: BLE001 - fall back to the model's dataset
            self.log(f"  (results dataset: {java_message(exc).splitlines()[0]}; using the model's)")
            return self.dataset_label(component)

    def results(self, component: str, intercalation: bool = False) -> dict[str, Any]:
        import numpy as np

        dataset = self._results_dataset(component)
        out: dict[str, Any] = {"time_s": np.asarray(self.model.evaluate("t", "s", dataset=dataset)).ravel()}
        columns = dict(OUTPUTS[component])
        if intercalation:
            columns.update(SOC_OUTPUTS[component])
        for col, (expr, unit) in columns.items():
            try:
                val = self.model.evaluate(expr, unit, dataset=dataset) if unit else \
                    self.model.evaluate(expr, dataset=dataset)
                out[col] = np.asarray(val).ravel()
            except Exception as exc:  # noqa: BLE001
                self.log(f"  (could not evaluate {expr}: {exc.__class__.__name__})")
        out.update(self.domain_minima(component, len(out["time_s"])))
        return out

    # Lowest salt concentration inside the cell. In flow-by mode the electrode
    # pores are fed by diffusion, so they can be starved while the effluent looks
    # normal. Expressions in charge equivalents; domains 1 and 3 are the electrodes.
    MIN_EXPR = {"1d": "min(cK,cCl)", "multi_ion": "min(cCl,zK*cK+zCa*cCa)", "2d": "min(cK,cCl)"}
    # (electrode domains, whole-cell domains, minimum evaluation type)
    MIN_DOMAINS = {"1d": ([1, 3], [1, 2, 3], "MinLine"), "multi_ion": ([1, 3], [1, 2, 3], "MinLine"),
                   "2d": ([2, 4], [2, 3, 4], "MinSurface")}

    def _dataset_tag(self, component: str) -> str | None:
        """A dataset of this component's solution. A solution can have several datasets, some
        tied to another component (setting "comp"); prefer the one for this component."""
        comp = COMPONENTS[component]
        matches: list[tuple[str, str]] = []
        for tag in [str(t) for t in self.jm.result().dataset().tags()]:
            ds = self.jm.result().dataset(tag)
            try:
                if str(ds.getString("solution")) != comp.solution:
                    continue
            except Exception:  # noqa: BLE001 - not a solution dataset
                continue
            try:
                ds_comp = str(ds.getString("comp"))
            except Exception:  # noqa: BLE001
                ds_comp = ""
            matches.append((tag, ds_comp))
        for tag, ds_comp in matches:
            if ds_comp == comp.comp:
                return tag
        for tag, ds_comp in matches:
            if not ds_comp:
                return tag
        return matches[0][0] if matches else None

    def domain_minima(self, component: str, n_times: int) -> dict[str, Any]:
        """Time series of the minimum concentration in the electrodes and in the whole
        component, via temporary Line Minimum evaluations (removed again afterwards)."""
        import numpy as np
        out: dict[str, Any] = {}
        # A temporary Solution dataset pinned to this component: the model's own datasets
        # of a solution can belong to another component (e.g. a probe dataset of comp2).
        comp = COMPONENTS[component]
        datasets = self.jm.result().dataset()
        dset = "softer_minds"
        try:
            if dset in [str(t) for t in datasets.tags()]:
                datasets.remove(dset)
            ds = datasets.create(dset, "Solution")
            ds.set("solution", comp.solution)
            try:
                ds.set("comp", comp.comp)
            except Exception:  # noqa: BLE001 - older API: geometry instead of component
                ds.set("geom", self.jm.component(comp.comp).geom().tags()[0])
        except Exception as exc:  # noqa: BLE001
            self.log(f"  (minimum concentrations skipped: {java_message(exc).splitlines()[0]})")
            dset = self._dataset_tag(component)
            if dset is None:
                return out
        num = self.jm.result().numerical()
        elec, cell, ev_type = self.MIN_DOMAINS[component]
        for col, domains in (("min_c_electrodes_mM", elec), ("min_c_cell_mM", cell)):
            tag = f"softer_{col}"
            try:
                if tag in [str(t) for t in num.tags()]:
                    num.remove(tag)
                ev = num.create(tag, ev_type)
                ev.set("data", dset)
                ev.selection().set(domains)
                ev.set("expr", [self.MIN_EXPR[component]])
                ev.set("unit", ["mM"])
                vals = np.asarray([list(r) for r in ev.getReal()], dtype=float).ravel()
                if len(vals) == n_times:
                    out[col] = vals
                else:
                    self.log(f"  ({col}: got {len(vals)} values for {n_times} times; skipped)")
            except Exception as exc:  # noqa: BLE001
                lines = [ln.strip() for ln in java_message(exc).splitlines()
                         if ln.strip() and ln.strip().rstrip(":") not in ("Exception", "Messages")]
                self.log(f"  (could not evaluate {col}: {' | '.join(lines[:4])})")
            finally:
                try:
                    num.remove(tag)
                except Exception:  # noqa: BLE001
                    pass
        try:
            if "softer_minds" in [str(t) for t in datasets.tags()]:
                datasets.remove("softer_minds")
        except Exception:  # noqa: BLE001
            pass
        return out

    def save_copy(self, path: str | Path) -> None:
        path = Path(path)
        if path.resolve() == self.model_path.resolve():
            raise SofTerError("Refusing to overwrite the original SofTer.mph.")
        self.model.save(str(path))

    def close(self) -> None:
        try:
            self.client.clear()
        except Exception:  # noqa: BLE001
            pass
