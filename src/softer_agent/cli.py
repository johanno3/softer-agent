"""Command line: python -m softer_agent <command> ...

  check   FILE      validate a config and print the plan (no COMSOL needed)
  run     FILE      run the simulation(s) in COMSOL and write results
  inspect           open SofTer.mph and check that it matches this tool
  params            list all model parameters with defaults
"""

from __future__ import annotations

import argparse
import sys

from .catalog import COMPONENTS, NODES, PARAMETERS
from .config import ConfigError, build_plan, load_config


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", help="path to SofTer.mph (default: ../softer-cdi-comsol/model/SofTer.mph)")
    p.add_argument("--cores", type=int, help="number of processor cores COMSOL may use")
    p.add_argument("--comsol-version", help="COMSOL version to use if several are installed, e.g. 6.3")
    p.add_argument("--session", choices=["client-server", "stand-alone"], default="client-server",
                   help="how to start COMSOL (default: client-server)")


def cmd_check(args) -> int:
    try:
        plan = build_plan(load_config(args.config))
    except ConfigError as e:
        print(e)
        return 1
    print(plan.summary())
    print("\nConfig OK.")
    return 0


def cmd_run(args) -> int:
    from .comsol import SofTerError
    from .runner import run_config

    try:
        cfg = load_config(args.config)
        run_config(cfg, model_path=args.model, out_root=args.out, cores=args.cores,
                   version=args.comsol_version, session=args.session)
    except ConfigError as e:
        print(e)
        return 1
    except SofTerError as e:
        print(f"\nERROR: {e}")
        return 2
    return 0


def cmd_inspect(args) -> int:
    from .comsol import SofTerError, SofTerSession

    try:
        s = SofTerSession(args.model, cores=args.cores, version=args.comsol_version, session=args.session)
    except SofTerError as e:
        print(f"ERROR: {e}")
        return 2
    bad = 0
    try:
        for comp in COMPONENTS:
            print(f"\n{COMPONENTS[comp].description}")
            for key, node in NODES[comp].items():
                ok, actual = s.check_node(node)
                state = s.is_active(node)
                bad += not ok
                print(f"  {'ok ' if ok else 'BAD'} {'ON ' if state else 'off'} {key:<26} {actual}")
        print("\nParameters (value in model):")
        for name in ("C", "Rc", "mu_att_K", "Vext_0", "c0", "volFlow", "tSwitch"):
            print(f"  {name} = {s.get_parameter(name)}")
    finally:
        s.close()
    print("\nAll nodes found." if not bad else f"\n{bad} node(s) did not match; please report this.")
    return 0 if not bad else 3


def cmd_params(args) -> int:
    group = None
    for p in PARAMETERS.values():
        if p.group_label != group:
            group = p.group_label
            print(f"\n[{group}]")
        print(f"  {p.name:<14} {p.default:<36} {p.description}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="softer", description="Configure and run SofTer CDI simulations.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="validate a config and show what will be switched")
    p.add_argument("config")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("run", help="run a config in COMSOL")
    p.add_argument("config")
    p.add_argument("--out", default="results", help="folder for results (default: results)")
    _common(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("inspect", help="check that SofTer.mph matches this tool")
    _common(p)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("params", help="list model parameters")
    p.set_defaults(func=cmd_params)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
