#!/usr/bin/env python3
"""MP-Estimator: runs steps 1-4 for one or more cases.

A case is a folder with estimator_cfg.py (or the path of a config file); outputs go to its OUTPUT_DIR.

  python3 mpest_run.py example                        # all four steps
  python3 mpest_run.py example/estimator_cfg_table.py # a config file other than estimator_cfg.py
  python3 mpest_run.py example --steps 4              # only step 4 (e.g. after changing TARGET_GPU)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mpest_common import CFG_NAME, load_cfg  # noqa: E402
import mpest_step1_profile as s1  # noqa: E402
import mpest_step2_split as s2  # noqa: E402
import mpest_step3_scan as s3  # noqa: E402
import mpest_step4_estimate as s4  # noqa: E402

STEPS = {'1': s1, '2': s2, '3': s3, '4': s4}


def run_case(case, steps='1234'):
    c = load_cfg(case)
    for s in steps:
        STEPS[s].run(c)
    return c


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cases', nargs='+', help='case folders (with estimator_cfg.py) or config files')
    ap.add_argument('--steps', default='1234', help='steps to run, e.g. 34 (default 1234)')
    a = ap.parse_args()
    if set(a.steps) - set(STEPS):
        ap.error('--steps takes digits 1-4')
    for case in a.cases:
        if os.path.isdir(case) and not os.path.isfile(os.path.join(case, CFG_NAME)):
            print('=== %s: no %s, skipped' % (case, CFG_NAME))
            continue
        print('=== %s' % case)
        run_case(case, a.steps)
