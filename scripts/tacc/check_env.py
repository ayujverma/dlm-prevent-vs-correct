"""Can this Python environment run the harness? Run by setup.sh with each candidate's own interpreter.

Reads package metadata only, because importing torch exceeds the memory limit of the login nodes. It also checks
that every installed module is still there: SCRATCH deletes files that have not been read for 10 days, one by one.
"""

import sys
from importlib.metadata import PackageNotFoundError, distribution

NEED = {"torch": (2, 5), "transformers": (5, 19), "accelerate": (1, 0), "tokenizers": (0, 21), "safetensors": (0, 4),
        "huggingface_hub": (1, 0), "numpy": (1, 26), "pytest": (8, 0)}

problems, have = [], {}
if sys.version_info < (3, 11):
    problems.append(f"Python {sys.version.split()[0]} is older than 3.11")
for name, least in NEED.items():
    try:
        dist = distribution(name)
    except PackageNotFoundError:
        problems.append(f"{name} is missing")
        continue
    have[name] = dist.version
    if tuple(int(p) for p in dist.version.split("+")[0].split(".")[:2]) < least:
        problems.append(f"{name} {dist.version} is older than {least[0]}.{least[1]}")
    gone = sum(not f.locate().exists() for f in dist.files or () if f.suffix == ".py" or ".so" in f.name)
    if gone:
        problems.append(f"{gone} files of {name} are gone")
if "torch" in have and "+cu12" not in have["torch"]:
    problems.append(f"torch {have['torch']} is not a CUDA 12 build, which the driver on the A100 nodes needs")
if "transformers" in have and not have["transformers"].startswith("5."):
    problems.append(f"transformers {have['transformers']} is not version 5")
print("; ".join(problems) or f"Python {sys.version.split()[0]}, torch {have['torch']}, transformers {have['transformers']}")
sys.exit(bool(problems))
