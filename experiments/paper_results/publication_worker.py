#!/usr/bin/env python3
"""Internal worker: record input paths while running one publication analysis."""
import atexit
import json
import os
from pathlib import Path
import runpy
import sys
import numpy as np

root = Path(os.environ['PAPER_DATA']).resolve()
record = Path(os.environ['PAPER_INPUT_RECORD'])
seen = set()


def remember(path):
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    path = Path(os.path.abspath(os.fsdecode(path)))
    if path.is_relative_to(root) and path.suffix not in ('.py', '.pyc'):
        seen.add(str(path.relative_to(root)))


def audit(event, args):
    if event == 'open':
        path, mode, flags = args
        if (isinstance(mode, str) and mode.startswith('r')) or (mode is None and flags & 3 == 0):
            remember(path)


sys.addaudithook(audit)
original_fromfile = np.fromfile


def fromfile(file, *args, **kwargs):
    remember(file)
    return original_fromfile(file, *args, **kwargs)


np.fromfile = fromfile
atexit.register(lambda: record.write_text(json.dumps(sorted(seen), indent=2) + '\n'))
script = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[1:]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name='__main__')
