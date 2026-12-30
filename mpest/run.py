#!/usr/bin/env python3
"""MP-Estimator: runs kernel_profile, domain_split, source_scan and estimate, in this order, for one or more cases.

A case is a folder with estimator_cfg.py (or the path of a config file); outputs go to its OUTPUT_DIR.

  python3 mpest/run.py channel                             # everything
  python3 mpest/run.py channel --only source_scan estimate # only these, e.g. after changing the AMP arrays
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG_NAME, load_cfg  # noqa: E402
import domain_split  # noqa: E402
import estimate  # noqa: E402
import kernel_profile  # noqa: E402
import source_scan  # noqa: E402

SCRIPTS = {'kernel_profile': kernel_profile, 'domain_split': domain_split, 'source_scan': source_scan,
           'estimate': estimate}


def run_case(case, only=tuple(SCRIPTS)):
    c = load_cfg(case)
    for name, script in SCRIPTS.items():
        if name in only:
            script.run(c)
    return c


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cases', nargs='+', help='case folders (with estimator_cfg.py) or config files')
    ap.add_argument('--only', nargs='+', choices=list(SCRIPTS), default=list(SCRIPTS), help='run only these scripts')
    a = ap.parse_args()
    for case in a.cases:
        if os.path.isdir(case) and not os.path.isfile(os.path.join(case, CFG_NAME)):
            print('=== %s: no %s, skipped' % (case, CFG_NAME))
            continue
        print('=== %s' % case)
        run_case(case, a.only)
