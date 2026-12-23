"""Prepare pinned DA3 sources and verify local model files outside the repository."""

import hashlib
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download

CACHE = Path.home() / ".cache" / "atlasfield-v4"
SOURCE = "https://github.com/ByteDance-Seed/Depth-Anything-3.git"
REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
MODEL = "e08cab65ca0ec38e7826075418411ab90cab4da3"
DIGESTS = {
    "model.safetensors": "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf",
    "config.json": "a486e29e82b7ab4a7d4cefc1ea4526cfe2ae438a572c8ca98917cfbcde7447d2",
}


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    repo = CACHE / "da3"
    if not repo.exists():
        subprocess.run(["git", "clone", "--no-checkout", SOURCE, repo], check=True)
        subprocess.run(
            ["git", "-C", repo, "checkout", "--detach", REVISION], check=True
        )
    head = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    if head != REVISION or not (repo / "src/depth_anything_3/cfg.py").is_file():
        raise RuntimeError(f"Unexpected DA3 source. Move {repo} aside and rerun setup.")
    weights = CACHE / "weights"
    if not all((weights / name).is_file() for name in DIGESTS):
        snapshot_download(
            "depth-anything/DA3-SMALL",
            revision=MODEL,
            allow_patterns=list(DIGESTS),
            local_dir=weights,
        )
    for name, expected in DIGESTS.items():
        digest = hashlib.sha256()
        with (weights / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise RuntimeError(
                f"Checksum mismatch. Move {weights / name} aside and rerun setup."
            )
    print(f"DA3 Small ready in {CACHE}")


if __name__ == "__main__":
    main()
