"""Verify this TSP release from a clean checkout. Use --full for additional radio regeneration."""
import os,hashlib,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
def verify():
    if not __debug__:raise SystemExit('Please run without Python optimization (-O)')
    manifest=root/'SHA256SUMS'
    count=0
    for line in manifest.read_text('utf8').splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Checksum failed for {name}')
        count+=1
    print('Verified',count,'input files',flush=True)
def run(*args):
    print('\nRunning',' '.join(args),flush=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    subprocess.run([sys.executable,'-B','-X','utf8',*args],cwd=root,env=env,check=True)
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--full'],['--hashes'])
    verify()
    if '--hashes' in sys.argv:sys.exit(0)
    full='--full' in sys.argv
    run('checks/check_identities.py')
    run('window_controls/check.py',*(['--simulate'] if full else []))
    run('stage11/audit/results11.py')
    run('checks/earlier.py','--all')
    run('stage16/portable.py')
    run('stage18/portable.py')
    run('analysis/codebook_check.py')
    run('analysis/arithmetic.py')
    run('analysis/compiled.py')
    run('analysis/sensitivity.py','--run')
    run('analysis/users.py',*(['--run','4'] if full else []))
    if full:
        run('stage18/code/ablation18.py','4')
        run('stage18/code/ranks18.py','4')
    run('checks/quantities.py')
    run('figures/build.py')
    verify()
    print('PASS. Archived comparisons, added diagnostics and all ten figures verified.')

