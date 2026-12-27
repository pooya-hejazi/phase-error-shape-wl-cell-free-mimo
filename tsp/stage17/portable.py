"""Replay the exact locked files from a portable checkout without changing the working tree."""
from pathlib import Path
import tempfile, os, shutil, subprocess, sys

base=Path(__file__).resolve().parent
def place(src,dst):
    try:
        os.link(src,dst)
    except OSError:
        shutil.copyfile(src,dst)

def run():
    assert __debug__
    stage=17 if (base/"protocol17.md").is_file() else 16
    with tempfile.TemporaryDirectory(prefix="uplink-") as directory:
        root=Path(directory)
        for folder in ("code","audit","data","results"):
            shutil.copytree(base/folder,root/folder,copy_function=place,ignore=shutil.ignore_patterns("__pycache__"))
        # Git for Windows reserves AUX. Restore the recorded logical name only in this temporary tree.
        (root/"data/probes").rename(root/"data/aux")
        (root/"tmp").mkdir()
        for filename in [f"protocol{stage}.md"]+(["reproduce16.py"] if stage==16 else []):
            place(base/filename,root/filename)
        tests=[["reproduce16.py"]] if stage==16 else [
            ["audit/test17.py"],["audit/test_schedule17.py"],["code/replay17.py","verify"],["audit/independent17.py"]]
        for test in tests:
            subprocess.run([sys.executable,"-B","-X","utf8",*test],cwd=root,
                           env=dict(os.environ,OPENBLAS_NUM_THREADS="1"),check=True)

if __name__=="__main__":run()
