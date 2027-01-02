"""Every script here works inside one folder that is kept out of the repo. Name it in the environment variable HAIR_WORK."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HAIR = HERE.parent                      # groom.py, tied.py, jewelry.py, export_abc.py, fit.py
if not os.environ.get("HAIR_WORK"):
    sys.exit("Set HAIR_WORK to your work folder first. The README beside this script says what goes in it.")
W = Path(os.environ["HAIR_WORK"]).resolve()
os.chdir(W)
sys.path[:0] = [str(HERE), str(HAIR)]
