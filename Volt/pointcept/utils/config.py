"""Read the standalone Python configuration bundled with Volt."""

from pathlib import Path
from runpy import run_path

from addict import Dict


class Config(Dict):
    """Expose configuration dictionaries through the existing attribute-access interface."""

    @classmethod
    def fromfile(cls, filename):
        """Load standalone assignments; upstream config inheritance is intentionally omitted."""
        values = run_path(str(Path(filename)))
        return cls({key: value for key, value in values.items() if not key.startswith("__")})
