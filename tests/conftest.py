import os
import sys
from pathlib import Path

# CPU only, and always the files of the repository
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")
for name in ("QNO_DATA", "QNO_WEIGHTS", "QNO_RESULTS"):
    os.environ.pop(name, None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
