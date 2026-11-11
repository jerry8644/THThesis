"""Run only this requirement suite; no model downloads or real proof generation."""
import argparse
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--strict', action='store_true', help='Fail if any feature is unbound')
    parser.add_argument('--report', type=Path, help='Write a NEW report file')
    args = parser.parse_args()
    if args.strict:
        os.environ['THESIS_SCHEME_STRICT'] = '1'
    suite = unittest.defaultTestLoader.discover(str(ROOT), pattern='test_*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(total=result.testsRun, passed=result.testsRun-len(result.skipped)-len(result.failures)-len(result.errors), pending=len(result.skipped), failures=len(result.failures), errors=len(result.errors), all_features_verified=result.wasSuccessful() and not result.skipped, skipped=[{'test':t.id(),'reason':r} for t,r in result.skipped])
    print(json.dumps({k:v for k,v in report.items() if k!='skipped'}, ensure_ascii=False))
    if args.report:
        with args.report.open('x') as out:
            json.dump(report,out,ensure_ascii=False,indent=2)
    return 0 if report['all_features_verified'] else (2 if result.wasSuccessful() else 1)

if __name__ == '__main__':
    raise SystemExit(main())
