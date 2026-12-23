# AtlasField VTO

AtlasField V4 transfers a coat and jeans from two product photos onto a full-body portrait. It estimates clothing masks, joint positions and relative depth, then adjusts texture placement and lighting inside the detected clothing regions.

| Portrait | Coat | Jeans | V4 result |
| :---: | :---: | :---: | :---: |
| <img src="inputs/person.jpg" width="170" alt="Original portrait"> | <img src="inputs/coat.jpg" width="150" alt="Coat product photo"> | <img src="inputs/jeans.jpg" width="135" alt="Jeans product photo"> | <img src="outputs/real_outfit/inpaint_init_v4.png" width="170" alt="V4 composite"> |

[System design](docs/architecture.md) · [Training](docs/training.md) · [Future improvements](docs/roadmap.md)

## Run the example

Use Python 3.10 and Git. Run these commands from the repository root in PowerShell. The example was verified on Windows with a 4 GB GTX 1650. PyTorch selects CUDA when available and otherwise uses the CPU.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python scripts/setup_depth.py
atlasfield-vto
~~~

The first setup downloads pinned [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) source and [DA3 Small weights](https://huggingface.co/depth-anything/DA3-SMALL) into ~/.cache/atlasfield-v4. The first render downloads [SegFormer clothing weights](https://huggingface.co/mattmdjaga/segformer_b2_clothes) and torchvision Keypoint R-CNN weights into their usual caches. All image processing runs locally.

The default command replaces [the V4 PNG](outputs/real_outfit/inpaint_init_v4.png) after a successful render. It keeps masks, depth and intermediate images in memory. No AtlasField training is required.

## Use other photos

Create a separate folder containing these three JPEG files. Use one standing person facing the camera, with both legs visible. Choose front-facing garments photographed on a plain, contrasting background.

| File | Contents |
| --- | --- |
| person.jpg | Full-body portrait with a visible top and trousers |
| coat.jpg | Coat laid flat, with the front visible |
| jeans.jpg | Jeans laid flat, with the legs separated |

~~~powershell
python -m atlasfield.vto --inputs ./my-outfit --output ./outputs/my-result.png
~~~

Keep personal photos outside Git. The example paths in the table at the top are explicitly included by the repository's ignore rules.

## What to expect

The compositor follows the original outfit silhouette. A long coat can stop at the original jacket hem, and details can stretch around bent limbs. The example shows appearance transfer. It cannot predict physical fit or sizing. V4 handles one still image per invocation.

If clothing detection fails, try a clearer portrait with a visible waist and ankles. If a model download fails, verify network access and rerun setup or the render. Use a matching PyTorch and torchvision build for your GPU.
