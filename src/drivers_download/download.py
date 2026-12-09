"""Download every driver at its native cadence into data/raw/<source>/.

No merging or resampling happens here (see drivers_preprocessing). Sources are
independent and resumable (existing files are skipped). `derived` reads the
`omni` raw files, so it runs after it.
"""

from __future__ import annotations

import argparse
import logging
import sys

from .config import Config, load_config
from .sources import derived, f107, gfz, image, omni, solar_geometry, supermag

log = logging.getLogger("lstid")

SOURCES = {
    "omni": omni,
    "supermag": supermag,
    "image": image,
    "gfz": gfz,
    "f107": f107,
    "derived": derived,
    "sza": solar_geometry,
}
DEFAULT_ORDER = list(SOURCES)          # derived after omni


def run(cfg: Config, sources: list[str]) -> None:
    for name in sources:
        log.info("=== %s ===", name)
        try:
            SOURCES[name].download(cfg)
        except Exception:  # keep going; one source failing shouldn't kill the run
            log.exception("[orchestrator] %s failed", name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Download LSTID drivers.")
    parser.add_argument("--config", default=None, help="Path to drivers_download.yaml")
    parser.add_argument("--sources", nargs="+", choices=list(SOURCES),
                        default=DEFAULT_ORDER,
                        help="Subset of sources to download (default: all).")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    log.info("Time range %s .. %s | lon=%.1f lats=%s | out=%s",
             cfg.start, cfg.end, cfg.longitude, cfg.latitudes, cfg.output_dir)
    run(cfg, args.sources)
    log.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
