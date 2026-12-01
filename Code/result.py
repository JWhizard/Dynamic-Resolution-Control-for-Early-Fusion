"""Plot the project's accuracy, latency and energy results.

Reads the small result tables in data/ and writes figures to data/figures/.
Usage: python result.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from reproduce import plots  # noqa: E402

if __name__ == "__main__":
    plots.main()
