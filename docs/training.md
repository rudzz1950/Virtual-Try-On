# Garment model training

[Overview](../README.md) · [System design](architecture.md)

The training workflow learns a garment representation independently of V4. Run from the repository root after activating the environment.

~~~powershell
python -m pip install -e ".[training]"
python scripts/train_vae_and_gate2.py --help
python scripts/train_end_to_end_flow.py --help
~~~

## Workflow

1. The data package constructs garment catalogs, samples UV coordinates and separates training and validation garments. The default training path uses generated garments. The micro preset is the starting point for local experiments.
2. The VAE learns geometry, appearance and seam information. The validation module checks held-out surface structure and texture continuity. The trainer only writes frozen weights and latent statistics when validation passes.
3. The flow trainer reads the frozen VAE and normalization statistics, conditions on ResNet-18 image features and saves a flow checkpoint. Sampling produces a mesh, a texture atlas and a preview.

~~~powershell
python scripts/train_vae_and_gate2.py --preset micro --randomized
python scripts/train_end_to_end_flow.py --preset micro
~~~

Run the second command after the first succeeds. These commands can replace checkpoints under outputs/checkpoints. Preserve a separate copy before starting a new experiment. Only load trusted checkpoints.

| Directory | Purpose |
| --- | --- |
| src/atlasfield/data | Catalog generation, mesh loading and sampling |
| src/atlasfield/models | VAE, flow generator and sampling |
| src/atlasfield/losses and optim | Training objectives, optimizer and moving averages |
| src/atlasfield/meshing and metrics | Reconstruction and validation |
| outputs/checkpoints | Frozen weights and latent statistics, excluded from Git |
| data_external | Optional local data, excluded from Git |

## Optional real garment data

Use scripts/download_garmentcodedata.py and scripts/extract_garmentcodedata_parquet.py with --help to inspect the shard and extraction options. A partial download cannot be used as a dataset. These utilities prepare data separately. Running them alone does not switch the trainers to real meshes.
