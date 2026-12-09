"""Orchestrator + CLI for the preprocessing stage.

Flow: load each source -> clean (fill/range/despike) -> resample onto a common
grid -> outer-join into one table -> write table + coverage report.

    python scripts/drivers_preprocessing.py
    python scripts/drivers_preprocessing.py --sources omni gfz_ap30
    python scripts/drivers_preprocessing.py --config alt.yaml
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from .baseline import correct_baseline
from .clean import clean_frame
from .config import Config, load_config
from .io import load_source, write_coverage, write_output
from .merge import coverage_report, merge_sources
from .resample import build_grid, to_grid

log = logging.getLogger(__name__)


def run(cfg: Config, source_names: list[str] | None = None) -> pd.DataFrame:
    specs = cfg.sources
    if source_names:
        specs = [s for s in specs if s.name in source_names]
        if not specs:
            raise SystemExit(f"no configured sources match {source_names}")

    # 1. Load + 2. clean each source.
    loaded: dict[str, pd.DataFrame] = {}
    removed_all: dict[str, dict[str, int]] = {}
    for spec in specs:
        log.info("=== %s ===", spec.name)
        df = load_source(cfg, spec)
        if df.empty:
            loaded[spec.name] = df
            continue
        # Stuck-baseline (DC offset) correction before cleaning, if configured.
        if spec.baseline_correction:
            df, _ = correct_baseline(df, spec.baseline_correction)
        df, removed = clean_frame(df, cfg.clean)
        removed_all.update(removed)
        loaded[spec.name] = df

    # 3. Common grid + resample each source onto it.
    grid = build_grid(cfg, loaded)
    gridded = {name: to_grid(loaded[s.name], s, grid, cfg.cadence)
               for name, s in ((sp.name, sp) for sp in specs)}

    # 4. Merge + 5. report.
    merged = merge_sources(gridded, grid)
    report = coverage_report(merged, removed_all)

    write_output(cfg, merged)
    write_coverage(cfg, report)
    log.info("Done. %d features over %d timestamps.", merged.shape[1], len(merged))
    return merged


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Preprocess LSTID drivers.")
    parser.add_argument("--config", default=None,
                        help="Path to drivers_preprocessing.yaml")
    parser.add_argument("--sources", nargs="+", default=None,
                        help="Subset of configured sources (default: all).")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config)
    log.info("input=%s output=%s cadence=%s",
             cfg.input_dir, cfg.output_file, cfg.cadence)
    run(cfg, args.sources)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
