"""Make the racing modules in the flat GitHub checkout importable as a package."""
from pathlib import Path

# The project archive places the modules here, but the checkout has them one
# level up. Search this directory first so the original layout still works.
__path__.append(str(Path(__file__).resolve().parent.parent))
