#!/usr/bin/env python3
"""Run the OMNI environment generation loop.

Example usage:
    # Run 5 iterations with default settings
    python scripts/run_loop.py -n 5

    # Run with a specific model
    python scripts/run_loop.py -n 10 --model llama3.2

    # Run with verbose output
    python scripts/run_loop.py -n 5 -v
"""

import os
import subprocess
import sys
from pathlib import Path

# ---- Load .env BEFORE any omni imports ----
# This must happen first so env vars are set when omni.config is imported.
_project_root = Path(__file__).resolve().parent.parent
_env_file = _project_root / ".env"

if _env_file.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_env_file, override=True)
    except ImportError:
        # Manual fallback if python-dotenv is not installed
        with open(_env_file) as _f:
            for _line in _f:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _key, _, _value = _line.partition("=")
                    os.environ[_key.strip()] = _value.strip()

# Add src to path
src_path = _project_root / "src"
sys.path.insert(0, str(src_path))

from omni.loop import main

if __name__ == "__main__":
    main()
    
    # Run visualization and export all environments
    scripts_dir = Path(__file__).parent
    subprocess.run([sys.executable, str(scripts_dir / "visualize_envs.py"), "--export", "all_envs.txt"])
    
