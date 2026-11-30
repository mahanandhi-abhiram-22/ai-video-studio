"""AI Video Studio - Entry point.

Run: python main.py run
     python main.py status
"""

import sys
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cli import main

if __name__ == "__main__":
    main()