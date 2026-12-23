"""Download a disk-safe shard of ETH Zurich GarmentCodeData v2 (CC BY 4.0) from Hugging Face.

Repo: chibifire/datasource-garmentcodedata-v2-parquet (ungated, ~3 GB per shard).
Each shard contains paired:
  - specification (_specification.json): 2D sewing patterns & seam stitches
  - body_measurements (_body_measurements.yaml): target body measurements
  - design_params (_design_params.yaml): garment design parameters
  - sim_mesh (_sim.ply): draped 3D garment mesh
  - box_mesh (_boxmesh.ply): panels placed around the body before draping
  - pattern_svg (_pattern.svg): vector art of panels
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GarmentCodeData v2 shard")
    parser.add_argument("--config", choices=["default_body", "random_body"], default="default_body")
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data_external" / "garmentcodedata_v2"),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    remote = f"{args.config}/batch-{args.batch:02d}.parquet"
    print(f"Downloading {remote} -> {out_dir} ...")
    path = hf_hub_download(
        repo_id="chibifire/datasource-garmentcodedata-v2-parquet",
        filename=remote,
        repo_type="dataset",
        local_dir=str(out_dir),
    )
    size_mb = Path(path).stat().st_size / (1024 * 1024)
    print(f"Downloaded: {path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
