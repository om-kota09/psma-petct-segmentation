"""Load checkpoints without unpickling arbitrary objects, and check release files.

``torch.load(..., weights_only=True)`` only rebuilds tensors and plain Python
containers, so a tampered checkpoint cannot run code on load. Files from the
published release are also checked against their SHA-256 digests before loading.
"""

import hashlib
from pathlib import Path

RELEASE_TAG = "cohort-2026-12"
RELEASE_URL = "https://github.com/om-kota09/psma-petct-segmentation/releases/tag/" + RELEASE_TAG
# SHA-256 digests of the files attached to the cohort-2026-12 release.
RELEASE_SHA256 = {
    "unet_petct_epoch40.pt": "26c5d9d5280d1d64cfac249bf32ccfb4f155477cc386d22fadbe21cbd34e2e52",
    "unet_petct_config.json": "a6f8d4ebc569c11879b0cb8c5730ae34d0406ecbbb00ee6c2f21fe2b5253be2c",
    "unet_petct_validation_tuning.json": (
        "aa0e584eb13c17b2780dbe327ea1c41de4a17b3c5e4d092a2e4cfffe6184139f"
    ),
    "unet_petct_history.json": "382fda05be603b440b048de4821f186de298b08eea6bd17bb592abcb7ee286ed",
}


def sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    """Raise ValueError unless the file's SHA-256 equals ``expected``."""
    actual = sha256(path)
    if actual != expected.lower():
        raise ValueError(
            f"{Path(path).name}: SHA-256 is {actual}, expected {expected.lower()}. "
            "The file is corrupt or not the released one."
        )
    return actual


def release_digest(path):
    """The published digest for a file with a release name, else None."""
    return RELEASE_SHA256.get(Path(path).name)


def load_checkpoint(path, expected_sha256=None, map_location="cpu"):
    """Load a checkpoint dict with weights_only=True.

    If ``expected_sha256`` is given, or the file carries a release file name, the
    digest is checked first. Returns ``(state, sha256)``.
    """
    import torch

    expected = expected_sha256 or release_digest(path)
    digest = verify(path, expected) if expected else sha256(path)
    state = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(state, dict) or "model" not in state:
        raise ValueError(f"{Path(path).name}: not a checkpoint with a 'model' state dict")
    return state, digest
