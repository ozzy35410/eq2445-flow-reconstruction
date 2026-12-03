"""Test runner that can require all runtime tests instead of accepting skips."""
import argparse
import json
from pathlib import Path
import sys
import unittest


def test_ids(suite):
    result=[]
    for item in suite:
        result.extend(test_ids(item) if isinstance(item,unittest.TestSuite) else [item.id()])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-runtime', action='store_true')
    parser.add_argument('--require-module',action='append',default=[],help='Fail if this test module is absent from discovery')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/'tests'))
    ids=test_ids(suite)
    missing=[name for name in args.require_module if not any(i.startswith(name+'.') for i in ids)]
    if missing:
        print('Required test modules were not discovered: '+', '.join(missing)+'. Extract the complete code/test update.',file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(dict(tests_discovered=ids,tests_run=result.testsRun,
            required_modules=args.require_module,failures=len(result.failures),errors=len(result.errors),
            skipped=[dict(test=str(test),reason=reason) for test,reason in result.skipped]),indent=2)+'\n')
    if args.require_runtime and result.skipped:
        print('Required tests were skipped; environment is not ready.', file=sys.stderr)
        return 1
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
