"""Offline runner. Use --regenerate only in a working copy, as it overwrites result tables."""
import argparse,sys,subprocess,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
VERIFY=['check.py','audit/aggregate.py','referee/identities.py','referee/verify_exact.py',
        'referee/validate.py','referee/continuous.py','referee/crosscheck.py',
        'scheduling/check.py','field/verify.py','panel/verify.py',
        'referee/witness.py','desks/verify.py','transfer/verify.py','transfer/sensitivity.py --check']
REPLAY=['sim/simulate.py','sim/verify.py','sim/posterior/posterior.py',
        'sim/posterior/simulate_posterior.py','diagnostics/test.py','diagnostics/rounds.py',
        'text/analyze.py 64','text/diagnose.py','llm/analyze.py','panel/evaluate.py',
        'panel/bayes.py','scheduling/run.py','field/evaluate.py',
        'desks/collect.py desks/responses','desks/evaluate.py','transfer/evaluate.py',
        'transfer/sensitivity.py','evidence_plot.py','figures.py','empirical.py']
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--regenerate',action='store_true')
 args=parser.parse_args()
 if not __debug__:raise RuntimeError('Use normal Python with assertions enabled')
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
          PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',PYTHONOPTIMIZE='0')
 for cmd in (REPLAY if args.regenerate else [])+VERIFY:
  print('>>>',cmd,flush=True)
  subprocess.run([sys.executable,*cmd.split()],cwd=ROOT,env=env,check=True)
 print('All checks passed.')
