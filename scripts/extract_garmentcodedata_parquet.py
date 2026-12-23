"""Extract real 3D garment meshes & sewing specs from a GarmentCodeData v2 Parquet shard.

Usage (after downloading `default_body/batch-00.parquet` into `data_external/garmentcodedata_v2/`):
    python scripts/extract_garmentcodedata_parquet.py --parquet data_external/garmentcodedata_v2/default_body/batch-00.parquet --limit 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract _sim.ply + _specification.json from GarmentCodeData v2 parquet")
    parser.add_argument("--parquet", required=True, help="Path to batch-XX.parquet file")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parents[1] / "data_external" / "extracted_garments"),
    )
    parser.add_argument("--limit", type=int, default=100, help="Max number of garments to extract")
    args = parser.parse_args()

    p_path = Path(args.parquet)
    if not p_path.exists():
        raise FileNotFoundError(f"Parquet shard not found: {p_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(p_path)
    print(f"Opened {p_path.name} | row_groups={pf.num_row_groups} | schema={pf.schema_arrow.names}")

    saved = 0
    seen_ids: set[str] = set()
    wanted = {"sim_mesh", "specification", "box_mesh", "design_params", "body_measurements"}
    ext_map = {
        "sim_mesh": "_sim.ply",
        "specification": "_specification.json",
        "box_mesh": "_boxmesh.ply",
        "design_params": "_design_params.yaml",
        "body_measurements": "_body_measurements.yaml",
    }

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg)
        rows = tbl.to_pylist()
        for row in rows:
            kind = row.get("kind", "")
            if kind not in wanted:
                continue
            gid = str(row.get("garment_id") or row.get("name") or row.get("id") or f"rg{rg}_{saved}")
            if gid not in seen_ids and len(seen_ids) >= args.limit:
                continue
            seen_ids.add(gid)
            g_dir = out_dir / gid
            g_dir.mkdir(parents=True, exist_ok=True)
            payload = row.get("data") or row.get("bytes") or row.get("content")
            if isinstance(payload, (bytes, bytearray)):
                (g_dir / f"{gid}{ext_map[kind]}").write_bytes(payload)
            elif isinstance(payload, str):
                (g_dir / f"{gid}{ext_map[kind]}").write_text(payload, encoding="utf-8")
            saved += 1
        if len(seen_ids) >= args.limit:
            break

    print(f"Extracted {len(seen_ids)} real garments ({saved} files) -> {out_dir}")


if __name__ == "__main__":
    main()
