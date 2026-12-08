"""Dataset-specific training and evaluation entry points."""


import json
import sys


def print_progress(epoch, **fields):
    print(json.dumps({"epoch": epoch, **fields}), file=sys.stderr, flush=True)
