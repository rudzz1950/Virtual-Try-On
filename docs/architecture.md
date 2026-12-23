# System design

[Overview](../README.md) · [Training](training.md) · [Roadmap](roadmap.md)

## Runtime boundary

The CLI owns file access. The render function takes three RGB arrays and returns one RGB array. It coordinates the stages in process. The first version of this API targets one portrait at a time, with no server, database, background queue or external image processing service.

~~~mermaid
flowchart TD
    CLI[CLI reads and orients JPEGs] --> P[Portrait]
    CLI --> G[Coat and jeans]
    P --> S[SegFormer masks]
    P --> K[Keypoint R-CNN joints]
    P --> D[DA3 Small relative depth]
    G --> E[Extract product foregrounds]
    S --> F[Fit coat and warp each leg]
    K --> F
    E --> F
    F --> L[Contact shadows, tone and grain]
    L --> R[Depth-guided resampling and compositing]
    D --> R
    S --> R
    P --> R
    R --> W[Write one PNG atomically]
~~~

Arrows show data dependencies. Execution is sequential. The depth model runs after the first composite is ready and sees the original portrait. This avoids estimating geometry from artifacts introduced by the garment warp.

## Module contracts

All modules below live in [src/atlasfield/vto](../src/atlasfield/vto).

| Module | Responsibility | Output |
| --- | --- | --- |
| __main__.py | Validate paths, apply EXIF orientation and handle output replacement | One RGB PNG |
| pipeline.py | Coordinate rendering without writing intermediate files | Portrait-sized RGB array |
| clothing_parser.py | Segment the portrait and remove border-connected product backgrounds | Boolean masks and cropped garments with alpha |
| pose_estimator.py | Choose the highest-scoring person | 17 COCO joints in portrait pixels |
| fitting.py | Resize the coat core and split the trouser warp along the hip-to-ankle midline | Composite and two garment masks |
| lighting.py | Apply contact shadows, directional light, tone and seeded grain | Initial RGB composite |
| depth.py | Load DA3 Small, normalize the portrait and resize the prediction | Positive relative depth at portrait resolution |
| depth_refine.py | Resample textures, shade depth transitions and restore excluded pixels | Final RGB composite |

## Image and occlusion rules

- RGB arrays use height by width by three channels, with unsigned 8-bit values. Masks and relative depth share the portrait pixel grid. Depth is unitless and smaller values are nearer.
- Protected labels take precedence over the coat, which takes precedence over trousers. The final image starts as a copy of the original. Only the two accepted garment masks receive new pixels.
- Depth smoothing uses samples within the current garment. Local slopes shift texture coordinates. The shift decreases near the silhouette to limit color bleeding.
- A nearby protected object can cast an extra contact shadow when it is closer than the clothing surface. The coat can similarly shade trousers. Mask errors still propagate to the result.
- The coat is cropped and fitted to upper-body bounds. Current geometry cannot extend the coat below those bounds. The [roadmap](roadmap.md) prioritizes this limitation.

## Resources and failure handling

SegFormer and Keypoint R-CNN are cached in process. DA3 is loaded for the render using the source and weights prepared by [setup_depth.py](../scripts/setup_depth.py). Setup checks the Git revision and both weight and configuration file hashes. The CLI selects CUDA where available. CPU execution is supported by the code path but has not been benchmarked.

A missing person, missing clothing regions or invalid depth aborts the render. The CLI writes the complete PNG to a temporary file in the output directory before replacing the target. Concurrent invocations should use distinct output paths.

## Training boundary

The atlas data, models, losses, optimization, metrics and meshing packages are a separate research workflow. Its checkpoints are local artifacts. The photo renderer does not load the VAE or Flow DiT. Future integration should accept an explicit garment representation and preserve the same portrait-space mask and output contracts.
