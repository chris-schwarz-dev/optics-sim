"""python -m lensapp : interactive camera-lens simulator."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lensapp.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
