# inversion/run_all.py
"""
Batch inversion runner: inverts all stimuli for one or more models.

Models are loaded one at a time; all stimuli for a model are processed
before the next model is loaded.

Interrupted runs resume automatically via per-model checkpoint files:
    output/inversion/<model_name>/checkpoint.json

Usage
-----
    # Single model
    python inversion/run_all.py --model sd_v1_5

    # Multiple models (space-separated)
    python inversion/run_all.py --model sd_v1_5 sd3_medium flux_dev

    # Entire architecture group
    python inversion/run_all.py --group ddim
    python inversion/run_all.py --group ddim_pixel
    python inversion/run_all.py --group flow_matching
    python inversion/run_all.py --group flow_matching_pixel

    # All ten models sequentially
    python inversion/run_all.py --all-models

    # Filter to specific illusion types
    python inversion/run_all.py --model sd_v1_5 --illusion simultaneous_contrast white_illusion

    # Discover stimuli only — no model loading, no inversion
    python inversion/run_all.py --all-models --dry-run

    # List available models, groups, and illusion types
    python inversion/run_all.py --list
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup: allow running as  python inversion/run_all.py  from project root
# ---------------------------------------------------------------------------
_here = Path(__file__).parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import config as cfg

# Root-level logger: only warnings/errors bubble up here.
# Each inverter manages its own per-model file + stream handler.
logging.basicConfig(
    level   = logging.WARNING,
    format  = "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt = "%Y-%m-%d %H:%M:%S",
)


# ---------------------------------------------------------------------------
# Inverter factory
# ---------------------------------------------------------------------------

def _get_inverter_class(group: str, inverter: str | None = None):
    """Return the concrete BaseInverter subclass for the given model group.

    An explicit ``"inverter"`` key in the model config takes precedence over
    the group (ADM shares DeepFloyd's group "ddim_pixel" for the analysis
    but needs its own inverter class)."""
    if inverter == "adm":
        from adm_inverter import ADMInverter
        return ADMInverter
    if inverter is not None:
        raise ValueError(f"Unknown inverter: {inverter!r}")
    if group == "ddim":
        from ddim_inverter import DDIMInverter
        return DDIMInverter
    elif group == "ddim_pixel":
        from deepfloyd_inverter import DeepFloydInverter
        return DeepFloydInverter
    elif group == "flow_matching":
        from flow_matching_inverter import FlowMatchingInverter
        return FlowMatchingInverter
    elif group == "flow_matching_pixel":
        from pixeldit_inverter import PixelDiTInverter
        return PixelDiTInverter
    else:
        raise ValueError(f"Unknown model group: {group!r}")


# ---------------------------------------------------------------------------
# Argument resolution helpers
# ---------------------------------------------------------------------------

def _resolve_models(args: argparse.Namespace) -> list[str]:
    """
    Return the ordered list of model keys to process, in config order.
    """
    all_keys = list(cfg.MODEL_CONFIGS)

    if args.all_models:
        return all_keys

    if args.group:
        selected = [k for k, v in cfg.MODEL_CONFIGS.items() if v["group"] == args.group]
        if not selected:
            _available_groups = sorted({v["group"] for v in cfg.MODEL_CONFIGS.values()})
            print(f"[error] No models found for group {args.group!r}.")
            print(f"        Available groups: {_available_groups}")
            sys.exit(1)
        return selected

    # args.model is a list (validated by argparse choices)
    unknown = [m for m in args.model if m not in cfg.MODEL_CONFIGS]
    if unknown:
        print(f"[error] Unknown model key(s): {unknown}")
        print(f"        Available: {all_keys}")
        sys.exit(1)
    return list(args.model)


# ---------------------------------------------------------------------------
# --list
# ---------------------------------------------------------------------------

def _show_list() -> None:
    """Print a formatted overview of all models and illusion types."""
    print()
    print("Models")
    print("─" * 64)
    print(f"  {'key':<18}  {'group':<20}  {'res':>5}  {'steps':>5}  model_id")
    print(f"  {'─'*18}  {'─'*20}  {'─'*5}  {'─'*5}  {'─'*24}")
    for key, mc in cfg.MODEL_CONFIGS.items():
        print(
            f"  {key:<18}  {mc['group']:<20}  {mc['resolution']:>5}  "
            f"{mc['num_inversion_steps']:>5}  {mc['model_id']}"
        )

    groups = sorted({v["group"] for v in cfg.MODEL_CONFIGS.values()})
    print(f"\n  --group choices: {' | '.join(groups)}")

    print()
    print("Illusion types")
    print("─" * 64)
    for ill in cfg.ILLUSION_TYPES:
        print(f"  {ill}")
    print()


# ---------------------------------------------------------------------------
# Per-model runner
# ---------------------------------------------------------------------------

def _run_model(
    model_name: str,
    illusion_types: list[str],
    dry_run: bool,
) -> bool:
    """
    Instantiate the appropriate inverter and run it over all stimuli.
    Returns True on success, False if an unhandled exception was raised.
    The model is kept in memory only for the duration of this call.
    """
    model_cfg = cfg.MODEL_CONFIGS[model_name]

    try:
        InverterClass = _get_inverter_class(model_cfg["group"], model_cfg.get("inverter"))
        inverter = InverterClass(
            model_name    = model_name,
            model_config  = model_cfg,
            stimuli_root  = cfg.STIMULI_DIR,
            output_root   = cfg.INVERSION_OUTPUT_DIR,
            capture_steps = cfg.CAPTURE_STEPS,
            log_level     = logging.INFO,
        )
        try:
            inverter.run(
                illusion_types = illusion_types,
                resolution     = model_cfg["resolution"],
                dry_run        = dry_run,
            )
        finally:
            # Release this model's GPU/CPU memory before the next model in a
            # multi-model run (--all-models / --group).  Without this, the
            # previous pipeline can survive until garbage collection and the
            # next load may OOM.
            _release_memory(inverter)
        return True

    except Exception:
        logging.exception(f"[{model_name}] Unhandled error — skipping to next model")
        _release_memory(None)
        return False


def _release_memory(inverter) -> None:
    import gc
    if inverter is not None:
        for h in list(inverter.logger.handlers):
            if isinstance(h, logging.FileHandler):
                h.close()
                inverter.logger.removeHandler(h)
        for attr in ("pipeline", "unet", "vae", "scheduler"):
            if hasattr(inverter, attr):
                setattr(inverter, attr, None)
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog        = "run_all.py",
        description = "Batch inversion runner for the visual illusion × diffusion model experiment.",
        formatter_class = argparse.RawDescriptionHelpFormatter,
        epilog      = __doc__,
    )

    # ── Target selection (mutually exclusive, none required at parse time) ──
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--model",
        nargs   = "+",
        metavar = "MODEL",
        choices = list(cfg.MODEL_CONFIGS.keys()),
        help    = "One or more model keys (e.g. --model sd_v1_5 sd3_medium).",
    )
    target.add_argument(
        "--group",
        metavar = "GROUP",
        choices = sorted({v["group"] for v in cfg.MODEL_CONFIGS.values()}),
        help    = "All models in one architecture group "
                  "(ddim | ddim_pixel | flow_matching | flow_matching_pixel).",
    )
    target.add_argument(
        "--all-models",
        action  = "store_true",
        help    = "Run all ten models sequentially.",
    )

    # ── Filters ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--illusion",
        nargs   = "+",
        metavar = "TYPE",
        choices = cfg.ILLUSION_TYPES,
        default = list(cfg.ILLUSION_TYPES),
        help    = "Illusion type(s) to process (default: all).",
    )

    # ── Execution mode ────────────────────────────────────────────────────
    parser.add_argument(
        "--dry-run",
        action  = "store_true",
        help    = "Discover stimuli and log them without loading models or inverting.",
    )

    # ── Info ──────────────────────────────────────────────────────────────
    parser.add_argument(
        "--list",
        action  = "store_true",
        help    = "Print available models and illusion types, then exit.",
    )

    args = parser.parse_args()

    # --list is standalone: show info and exit before any other logic
    if args.list:
        _show_list()
        sys.exit(0)

    # Require exactly one target selector; provide a helpful hint
    if not (args.model or args.group or args.all_models):
        parser.error(
            "one of --model / --group / --all-models is required.\n"
            "  Tip: run with --list to see available models and illusion types."
        )

    models     = _resolve_models(args)
    illusions  = args.illusion
    dry_run    = args.dry_run

    # ── Run header ────────────────────────────────────────────────────────
    mode_tag = "DRY RUN · " if dry_run else ""
    print(f"\n{'='*62}")
    print(f"  {mode_tag}run_all.py")
    print(f"  Models     ({len(models)}) : {', '.join(models)}")
    print(f"  Illusions  ({len(illusions)}) : {', '.join(illusions)}")
    print(f"{'='*62}\n")

    # ── Sequential model loop ─────────────────────────────────────────────
    results: dict[str, bool] = {}
    wall_start = time.time()

    for idx, model_name in enumerate(models, start=1):
        mc = cfg.MODEL_CONFIGS[model_name]
        print(f"[{idx}/{len(models)}] {model_name}  "
              f"({mc['group']}, {mc['resolution']} px, "
              f"{mc['num_inversion_steps']} steps)")

        t0 = time.time()
        ok = _run_model(model_name, illusions, dry_run)
        elapsed = time.time() - t0

        results[model_name] = ok
        status = "done" if ok else "ERROR"
        print(f"       └─ {status}  ({elapsed:.0f} s)\n")

    # ── Final summary ─────────────────────────────────────────────────────
    total = time.time() - wall_start
    n_ok   = sum(results.values())
    n_fail = len(results) - n_ok

    print(f"{'='*62}")
    print(f"  {n_ok}/{len(results)} models succeeded  (wall time {total:.0f} s)")
    for model_name, ok in results.items():
        mark = "✓" if ok else "✗"
        print(f"    {mark}  {model_name}")
    print(f"{'='*62}\n")

    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
