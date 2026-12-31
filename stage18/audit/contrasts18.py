"""Compatibility launcher for Fig. 9 in the revised package."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'figures'),str(ROOT/'stage16/code')]
from contrasts import build
if __name__=='__main__':
    (ROOT/'generated').mkdir(exist_ok=True)
    build()
