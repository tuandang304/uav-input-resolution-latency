"""Resolve the experiment revision even on workers without a Git checkout."""
import hashlib
import os
from pathlib import Path

ARCHIVE_COMMIT = "$Format:%H$"


def revision():
    commit = os.getenv("ORX_COMMIT") or ARCHIVE_COMMIT
    if len(commit) in (40, 64) and all(c in "0123456789abcdef" for c in commit.lower()):
        return commit
    # A plain file copy has no Git metadata. Label the digest separately.
    digest = hashlib.sha256()
    for name in ("study.py", "visdrone.py", "revision.py", "orx_run.py", "scorer.py", "plan.json"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return "source-sha256:" + digest.hexdigest()
