"""Pytest bootstrap: make the project root importable and keep tests offline.

Adding the project root to sys.path lets tests do `import config`,
`from src import ...` exactly like the real application does.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
