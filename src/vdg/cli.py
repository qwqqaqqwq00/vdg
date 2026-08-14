"""VDG command-line interface.

Subcommands:

  vdg devices                                 list registered device plugins
  vdg models                                  list registered load plugins
  vdg simulate --device X --model Y --scenario S [--skills a,b]
                                              run a single performance-energy
                                              simulation
  vdg govern  --device X --model Y --scenario S [--energy-budget N]
                                              run the full governance pipeline
  vdg probe   --device X [--model Y] [--precision P]
                                              run NumericalProbe on a device
  vdg report                                  print a system status report
  vdg -h | --help                             show usage

The no-argument form prints the version banner and registered-plugin
inventory (preserving the foundation CLI contract), so vdg with no args is
a quick health check that the registry and energy models are wired.
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import __version__
from .core.registry import REGISTRY
from .core.scenario import BUILTIN_SCENARIOS
from .core.simulator import PerformanceEnergySimulator

__all__ = ["main"]


# --------------------------------------------------------------------------
# Info / usage banners (preserve the foundation CLI contract: main([]) prints
# "VDG" + version + plugin inventory including energy_model/tdp; main(["-h"])
# prints a block containing "Usage").
# --------------------------------------------------------------------------
def _format_plugins() -> str:
    REGISTRY.discover()
    kinds = REGISTRY.kinds()
    if not kinds:
        return "No plugins registered yet (phase-2 devices/loads/skills not installed)."
    lines = []
    for kind in sorted(kinds):
        names = REGISTRY.names(kind)
        lines.append(kind + " (" + str(len(names)) + "): " + ", ".join(sorted(names)))
    return "\n".join(lines)


def _print_info() -> None:
    print("VDG (Video Diffusion Governance) " + __version__)
    print("-" * 48)
    print(_format_plugins())


def _print_usage() -> None:
    print("")
    print("Usage: vdg <command> [options]")
    print("")
    print("Commands:")
    print("  devices                                 list registered device plugins")
    print("  models                                  list registered load plugins")
    print("  simulate --device X --model Y --scenario S [--skills a,b]")
    print("                                          run a single simulation")
    print("  govern  --device X --model Y --scenario S [--energy-budget N]")
    print("                                          run the full governance pipeline")
    print("  probe   --device X [--model Y] [--precision P]")
    print("                                          run NumericalProbe on a device")
    print("  report                                  print a system status report")
    print("  -h | --help                             show this help")
    print("")
    print("Scenarios: " + ", ".join(BUILTIN_SCENARIOS.names()))


# --------------------------------------------------------------------------
# Resolution helpers
# --------------------------------------------------------------------------
def _resolve_device(name: str):
    cls = REGISTRY.get("device", name)
    if cls is None:
        raise KeyError(
            "Unknown device: " + repr(name)
            + ". Registered: " + ", ".join(sorted(REGISTRY.names("device")))
            + "."
        )
    return cls()


def _resolve_load(name: str):
    cls = REGISTRY.get("load", name)
    if cls is None:
        raise KeyError(
            "Unknown load: " + repr(name)
            + ". Registered: " + ", ".join(sorted(REGISTRY.names("load")))
            + "."
        )
    return cls()


def _resolve_scenario(name: str):
    return BUILTIN_SCENARIOS.get(name)


def _resolve_skills(names_csv: str, device, load):
    if not names_csv:
        return []
    skills = []
    for raw in names_csv.split(","):
        nm = raw.strip()
        if not nm:
            continue
        cls = REGISTRY.get("skill", nm)
        if cls is None:
            raise KeyError("Unknown skill: " + repr(nm) + ".")
        inst = cls()
        if not inst.applicable(device, load):
            print("warning: skill " + repr(nm) + " not applicable; skipping.", file=sys.stderr)
            continue
        skills.append(inst)
    return skills


# --------------------------------------------------------------------------
# Output formatters
# --------------------------------------------------------------------------
def _print_result(result) -> None:
    print("Simulation result")
    print("  latency:        " + format(result.latency_s, ".2f") + " s")
    print("  energy:         " + format(result.energy_j, ".0f") + " J")
    print("  quality:        " + format(result.quality_score, ".2f"))
    print("  peak memory:    " + format(result.peak_memory_gb, ".2f") + " GB")
    print("  throughput:     " + format(result.throughput_tokens_s, ".0f") + " tokens/s")
    print("  tokens/steps:   " + str(result.tokens) + " / " + str(result.steps))
    print("  precision/attn: " + result.precision + " / " + result.attention_backend)
    print("  pareto tag:     " + result.pareto_tag)
    if result.breakdown:
        print("  breakdown (s):")
        for k in ("denoise", "attention", "ffn", "vae_decode", "te_encode"):
            if k in result.breakdown:
                print("    " + k + ": " + format(result.breakdown[k], ".3f"))
    if result.warnings:
        print("  warnings:")
        for w in result.warnings:
            print("    - " + w)


def _print_probe(report) -> None:
    print("NumericalProbe report")
    print("  device:    " + report.device_name)
    print("  precision: " + report.precision
          + " (" + ("simulated" if report.simulated else "measured") + ")")
    print("  divergence: " + ("DETECTED" if report.has_failure else "none"))
    print("  results (" + str(len(report.results)) + "):")
    for r in report.results:
        print("    [" + r.status + "] " + r.op + "  max_diff=" + format(r.max_diff, ".3g")
              + "  nan_count=" + str(r.nan_count))
        print("        input: " + r.input_desc)
    suggested = report.repair_skills_suggested
    print("  repair skills suggested: " + (", ".join(suggested) if suggested else "none"))
    print("")
    print(report.summary)


# --------------------------------------------------------------------------
# Subcommand handlers
# --------------------------------------------------------------------------
def _cmd_devices(args) -> int:
    REGISTRY.discover()
    names = REGISTRY.names("device")
    if not names:
        print("No devices registered. Install device plugins in vdg/devices.")
        return 0
    print("Registered devices (" + str(len(names)) + "):")
    for n in sorted(names):
        cls = REGISTRY.get("device", n)
        try:
            spec = cls().spec()
            print("  " + n + "  (" + spec.category + ", " + format(spec.memory_gb, ".0f")
                  + "GB, " + ", ".join(spec.supported_precisions) + ")")
        except Exception as exc:
            print("  " + n + "  (spec unavailable: " + repr(exc) + ")")
    return 0


def _cmd_models(args) -> int:
    REGISTRY.discover()
    names = REGISTRY.names("load")
    if not names:
        print("No loads registered. Install load plugins in vdg/loads.")
        return 0
    print("Registered loads (" + str(len(names)) + "):")
    for n in sorted(names):
        cls = REGISTRY.get("load", n)
        try:
            c = cls().characteristics()
            print("  " + n + "  (" + c.model_name + ", " + format(c.params_b, ".1f")
                  + "B params, " + str(c.layers) + " layers, default "
                  + str(c.default_steps) + " steps)")
        except Exception as exc:
            print("  " + n + "  (characteristics unavailable: " + repr(exc) + ")")
    return 0


def _cmd_simulate(args) -> int:
    try:
        device = _resolve_device(args.device)
        load = _resolve_load(args.model)
        scenario = _resolve_scenario(args.scenario)
        skills = _resolve_skills(args.skills or "", device, load)
    except KeyError as exc:
        print("error: " + str(exc))
        return 1
    config = {
        "precision": args.precision,
        "steps": args.steps if args.steps is not None else scenario.steps,
        "utilization": 0.75,
    }
    if args.attention:
        config["attention_backend"] = args.attention
    # Step distillation's speedup must be marginal relative to the step count
    # actually being simulated (config['steps'] = --steps or scenario.steps),
    # not the model default -- otherwise an already-distilled scenario (e.g.
    # edge_npu 4-step) gets a spurious multiplier, and an explicit '--steps 4'
    # plus the skill speedup would double-count the reduction.
    if any(s.registry_name() == "step_distill" for s in skills):
        sc = dict(config.get("skill_configs") or {})
        dc = dict(sc.get("step_distill", {}))
        dc.setdefault("baseline_steps", config["steps"])
        sc["step_distill"] = dc
        config["skill_configs"] = sc
        config["distilled"] = True
    sim = PerformanceEnergySimulator()
    result = sim.simulate(device, load, skills_applied=skills, config=config, scenario=scenario)
    _print_result(result)
    return 0


def _cmd_govern(args) -> int:
    from .governance.pipeline import GovernancePipeline
    try:
        scenario = BUILTIN_SCENARIOS.get(args.scenario)
        device_cls = REGISTRY.get("device", args.device)
        load_cls = REGISTRY.get("load", args.model)
        if device_cls is None:
            raise KeyError(
                "Unknown device: " + repr(args.device)
                + ". Registered: " + ", ".join(sorted(REGISTRY.names("device"))) + "."
            )
        if load_cls is None:
            raise KeyError(
                "Unknown load: " + repr(args.model)
                + ". Registered: " + ", ".join(sorted(REGISTRY.names("load"))) + "."
            )
    except KeyError as exc:
        print("error: " + str(exc))
        return 1
    pipeline = GovernancePipeline()
    try:
        report = pipeline.run(
            args.device, args.model, scenario,
            energy_budget_j=args.energy_budget,
            latency_slo_s=args.latency_slo,
            quality_floor=args.quality_floor,
            max_memory_gb=args.max_memory,
            sim_probe=not args.real_probe,
        )
    except Exception as exc:
        print("error: governance run failed: " + repr(exc))
        return 1
    print(report.summary())
    print("")
    print("Rationale: " + report.rationale)
    if report.alternatives:
        print("")
        print("Alternatives (ranked):")
        for a in report.alternatives[:8]:
            tag = "estimate" if a.get("estimate_only") else ("feasible" if a.get("feasible") else "infeasible")
            print("  " + a["combo"] + "  latency=" + format(a["latency_s"], ".2f")
                  + "s energy=" + format(a["energy_j"], ".0f") + "J q=" + format(a["quality"], ".2f")
                  + " [" + tag + "]")
    if report.patch_instructions:
        print("")
        print("Patch instructions:")
        for block in report.patch_instructions:
            print(block)
            print("")
    if report.probe_summary:
        print("Probe: " + report.probe_summary.replace("\n", " | "))
    return 0


def _cmd_probe(args) -> int:
    from .agents.diagnostic import NumericalProbe
    from .core.contracts import DeviceCategory
    try:
        device = _resolve_device(args.device)
    except KeyError as exc:
        print("error: " + str(exc))
        return 1
    cat = device.spec().category
    if cat == DeviceCategory.APPLE_SILICON:
        probe_name = "mps"
    elif cat in (DeviceCategory.CONSUMER_NV, DeviceCategory.DATACENTER):
        probe_name = "cuda"
    else:
        probe_name = device.spec().name
    probe = NumericalProbe()
    if args.sim_probe:
        # Reproducible documented-thresholds path (host-independent).
        report = probe._probe_simulated(probe_name, args.precision)
    else:
        report = probe.probe_ops(probe_name, args.precision)
    _print_probe(report)
    return 0


def _cmd_report(args) -> int:
    REGISTRY.discover()
    print("VDG (Video Diffusion Governance) " + __version__ + " -- status report")
    print("=" * 56)
    print("")
    print("Registered plugins:")
    inv = _format_plugins()
    print("  " + inv.replace("\n", "\n  "))
    print("")
    print("Built-in scenarios (" + str(len(BUILTIN_SCENARIOS.names())) + "):")
    for s in BUILTIN_SCENARIOS.all():
        print("  " + s.name + "  " + str(s.resolution) + " " + str(s.frames) + "f/"
              + str(s.fps) + "fps, " + str(s.steps) + " steps, SLO "
              + format(s.latency_slo_s, ".0f") + "s, budget "
              + format(s.energy_budget_j, ".0f") + "J")
    print("")
    try:
        from .agents.accel_selector import RECIPES
        print("Acceleration recipe presets (" + str(len(RECIPES)) + "):")
        for r in RECIPES:
            print("  " + r.name + "  -> " + r.grounded_speedup
                  + "  [" + ", ".join(s[0] for s in r.skills) + "]")
    except Exception:
        pass
    return 0


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vdg",
        description="VDG (Video Diffusion Governance): simulate and govern "
                    "heterogeneous video DiT deployment.",
        add_help=True,
    )
    sub = parser.add_subparsers(dest="command")

    p_dev = sub.add_parser("devices", help="list registered device plugins")
    p_dev.set_defaults(func=_cmd_devices)

    p_mod = sub.add_parser("models", help="list registered load plugins")
    p_mod.set_defaults(func=_cmd_models)

    p_sim = sub.add_parser("simulate", help="run a single simulation")
    p_sim.add_argument("--device", required=True)
    p_sim.add_argument("--model", required=True)
    p_sim.add_argument("--scenario", required=True)
    p_sim.add_argument("--skills", default="", help="comma-separated skill names")
    p_sim.add_argument("--precision", default="bf16")
    p_sim.add_argument("--steps", type=int, default=None)
    p_sim.add_argument("--attention", default=None, help="attention backend")
    p_sim.set_defaults(func=_cmd_simulate)

    p_gov = sub.add_parser("govern", help="run the full governance pipeline")
    p_gov.add_argument("--device", required=True)
    p_gov.add_argument("--model", required=True)
    p_gov.add_argument("--scenario", required=True)
    p_gov.add_argument("--energy-budget", type=float, default=None, dest="energy_budget")
    p_gov.add_argument("--latency-slo", type=float, default=None, dest="latency_slo")
    p_gov.add_argument("--quality-floor", type=float, default=None, dest="quality_floor")
    p_gov.add_argument("--max-memory", type=float, default=None, dest="max_memory")
    p_gov.add_argument("--real-probe", action="store_true", default=False,
                       dest="real_probe",
                       help="use the live NumericalProbe (measured) instead of "
                            "the default simulated (documented-thresholds) path")
    p_gov.set_defaults(func=_cmd_govern)

    p_probe = sub.add_parser("probe", help="run NumericalProbe on a device")
    p_probe.add_argument("--device", required=True)
    p_probe.add_argument("--precision", default="bf16")
    p_probe.add_argument("--sim-probe", action="store_true", default=False,
                         dest="sim_probe",
                         help="force the simulated (documented-thresholds) probe "
                              "instead of the live measured path")
    p_probe.set_defaults(func=_cmd_probe)

    p_rep = sub.add_parser("report", help="print a system status report")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # No arguments -> banner + plugin inventory (foundation CLI contract).
    if not raw:
        _print_info()
        return 0
    # Global help / version handled manually so the output carries the exact
    # "Usage:" / version banner the foundation tests expect.
    if raw[0] in ("-h", "--help", "help"):
        _print_info()
        _print_usage()
        return 0
    if raw[0] in ("-v", "--version"):
        print("vdg " + __version__)
        return 0
    parser = _build_parser()
    try:
        ns = parser.parse_args(raw)
    except SystemExit as exc:
        # argparse prints usage/errors itself and exits; surface its code.
        return int(exc.code) if exc.code is not None else 2
    func = getattr(ns, "func", None)
    if func is None:
        _print_info()
        _print_usage()
        return 0
    try:
        return func(ns)
    except BrokenPipeError:
        return 0
    except Exception as exc:  # pragma: no cover - defensive top-level guard
        print("error: " + repr(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
