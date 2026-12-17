"""Compare your reproduced reports with the reference reports of the paper (results/reference/).

Every report written by the ierl modules is plain text. This script reads each reference report, finds the report of
the same name under $IERL_ROOT/runs, and compares them line by line after two normalisations:
  * paths: the value of $IERL_ROOT (and $IERL_RAW_DATA) is written as $IERL_ROOT, with "/" as separator;
  * run times: on lines that report a time (ms, s, min), the numbers are not compared, because they depend on
    the GPU and on its load.
Verdicts: IDENTICAL; SAME NUMBERS (only times or paths differ); NUMBERS DIFFER (largest absolute difference shown);
DIFFERENT (lines added, removed or reworded); MISSING (the report has not been produced yet).

Run from the repository root:
  python scripts/compare_reports.py                    (all reference reports)
  python scripts/compare_reports.py RSTPReid/eval_r2.txt evidence.txt     (only these)
"""
import argparse
import difflib
import os
import os.path as op
import re
import sys

sys.path.insert(0, op.dirname(op.dirname(op.abspath(__file__))))  # repository root
from ierl.paths import RAW_DATA, ROOT  # noqa: E402

REF = op.join(op.dirname(op.dirname(op.abspath(__file__))), 'results', 'reference')
NUM = re.compile(r'[-+]?\d+(?:\.\d+)?')
TIME = re.compile(r'\d\s*(?:ms|s|sec|min)\b|\btime\b', re.I)


def _flex(path):
    """regex that matches a path written with any mix of / and \\ (also doubled backslashes)"""
    parts = [re.escape(p) for p in re.split(r'[/\\]+', path) if p]
    return r'[/\\]+'.join(parts)


def sanitise(text):
    for value, name in ((ROOT, '$IERL_ROOT'), (RAW_DATA, '$IERL_RAW_DATA')):
        text = re.sub(_flex(value), lambda m: name, text, flags=re.I)
    return re.sub(r"\$IERL_(ROOT|RAW_DATA)[^\s'\",)\]]*",
                  lambda m: m.group(0).replace('\\\\', '/').replace('\\', '/'), text)


def skeleton(line):
    return NUM.sub('#', line)


def compare(ref_lines, new_lines):
    if ref_lines == new_lines:
        return 'IDENTICAL', ''
    if len(ref_lines) != len(new_lines) or any(skeleton(a) != skeleton(b) for a, b in zip(ref_lines, new_lines)):
        diff = list(difflib.unified_diff(ref_lines, new_lines, 'reference', 'yours', n=0, lineterm=''))
        return 'DIFFERENT', '\n'.join('      ' + d for d in diff[2:14])
    worst, where = 0.0, ''
    for a, b in zip(ref_lines, new_lines):
        if a == b or TIME.search(a):
            continue
        for x, y in zip(NUM.findall(a), NUM.findall(b)):
            d = abs(float(x) - float(y))
            if d > worst:
                worst, where = d, f'      reference: {a.strip()}\n      yours:     {b.strip()}'
    if worst == 0.0:
        return 'SAME NUMBERS', ''
    return f'NUMBERS DIFFER (largest difference {worst:g})', where


def main():
    p = argparse.ArgumentParser()
    p.add_argument('reports', nargs='*', help='reference reports to check (paths relative to results/reference)')
    p.add_argument('--runs', default=ROOT + '/runs', help='folder with your reports')
    a = p.parse_args()
    names = a.reports or sorted(op.relpath(op.join(d, f), REF).replace('\\', '/')
                                for d, _, fs in os.walk(REF) for f in fs)
    counts = {}
    for name in names:
        mine = op.join(a.runs, name)
        if not op.exists(mine):
            verdict, detail = 'MISSING', ''
        else:
            ref = open(op.join(REF, name), encoding='utf-8').read().splitlines()
            new = sanitise(open(mine, encoding='utf-8').read()).splitlines()
            verdict, detail = compare(ref, new)
        counts[verdict.split(' (')[0]] = counts.get(verdict.split(' (')[0], 0) + 1
        print(f'{verdict:45s} {name}')
        if detail:
            print(detail)
    print('\nsummary:', ', '.join(f'{v} {k}' for k, v in counts.items()))


if __name__ == '__main__':
    main()
