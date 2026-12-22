#!/usr/bin/env python3
"""Runs the RK3D example in both step-3 modes and compares every output file with example/expected*/.

  python3 tests/test_example.py    # prints OK, or the lines that differ; exit status 1 on a difference
"""
import contextlib
import difflib
import io
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
sys.path.insert(0, os.path.join(HERE, 'mpest'))
from common import load_cfg  # noqa: E402
from run import STEPS  # noqa: E402

CASES = (('estimator_cfg.py', 'expected'), ('estimator_cfg_table.py', 'expected_table'))
SKIP = re.compile(r'^# \w+_file = ')          # output paths differ between runs


def lines(path):
    return [l.rstrip('\n') for l in open(path) if not SKIP.match(l)]


def main():
    bad = 0
    for cfg, expected in CASES:
        c = load_cfg(os.path.join(HERE, 'example', cfg), mkdir=False)
        with tempfile.TemporaryDirectory() as tmp:
            for k in ('STEP1_FILE', 'STEP2_FILE', 'STEP3_FILE', 'ESTIMATE_FILE'):
                c[k] = os.path.join(tmp, os.path.basename(c[k]))
            with contextlib.redirect_stdout(io.StringIO()):
                for s in '1234':
                    STEPS[s].run(c)
            for name in sorted(os.listdir(tmp)):
                want = os.path.join(HERE, 'example', expected, name)
                d = list(difflib.unified_diff(lines(want), lines(os.path.join(tmp, name)), 'expected', 'now', n=0, lineterm=''))
                print('%-45s %s' % (os.path.join(expected, name), 'OK' if not d else 'DIFFERS'))
                if d:
                    bad += 1
                    print('\n'.join('    ' + l for l in d[:20]))
    print('all outputs match' if not bad else '%d file(s) differ' % bad)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
