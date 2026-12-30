"""Build the Pages site: download live city data, run the pipeline, write site/index.html.

    python build_site.py                      # download current-year data, write site/index.html
    python build_site.py --year 2026
    python build_site.py --payments p.csv --meters m.csv   # use local files, no download

Exits non-zero (so a scheduled run fails and the old page stays up) if the
data looks wrong instead of publishing a half-built page.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import parking_utils as pu


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, help="payments year (default: current year)")
    ap.add_argument("--out", default="site", help="output directory (default: site)")
    ap.add_argument("--payments", help="local payments CSV (skips the download)")
    ap.add_argument("--meters", help="local meter inventory CSV (skips the download)")
    args = ap.parse_args(argv)

    t0 = time.time()
    if args.payments and args.meters:
        payments, meters = args.payments, args.meters
    else:
        print("Fetching city data (cached copy reused if unchanged)...", flush=True)
        payments, meters = pu.fetch_live_data(args.year)
    print(f"Payments: {payments}\nMeters:   {meters}", flush=True)

    r = pu.run_pipeline(payments, meters)
    poles, days = r["poles"], r["days"]

    # Sanity checks: fail loudly rather than publish garbage.
    live = poles[poles["available_min"] > 0]
    problems = []
    if len(days) < 20:
        problems.append(f"only {len(days)} enforcement days found")
    if len(live) < 500:
        problems.append(f"only {len(live)} poles with data (expected ~1,200)")
    if not (r["spots"] > 1).any():
        problems.append("no multi-space poles detected")
    overall = live["paid_min"].sum() / live["available_min"].sum()
    if not (0.05 < overall < 0.95):
        problems.append(f"overall utilization {overall:.1%} is implausible")
    if problems:
        print("ERROR: " + "; ".join(problems), file=sys.stderr)
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    page = pu.build_html(poles, r, days, out / "index.html")
    print(f"{len(live):,} poles, {int(live['spots'].sum()):,} spots, "
          f"{len(days)} enforcement days ({days.min().date()} to {days.max().date()}), "
          f"overall utilization {overall:.1%}")
    print(f"Wrote {page} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
