# Future improvements

[Overview](../README.md) · [System design](architecture.md)

These are proposed milestones. V4 is the current baseline.

| Order | Work | How to evaluate it |
| --- | --- | --- |
| V4.1 | Align shoulders, collar and sleeves with pose landmarks | Check neckline placement and bent arms on multiple portraits. |
| V4.2 | Preserve garment length and proportions beyond the source mask | A long trench coat should extend below a short jacket hem without covering hands or the bag. |
| V4.3 | Improve fabric folds, seam continuity and texture transfer | Inspect waist, elbows, knee creases and patterns at full resolution. |
| V5 | Add optional diffusion refinement within editable regions | Compare against V4 and check that faces and background pixels remain intact. |
| V5.1 | Protect logos, buttons and repeating patterns | Compare product detail crops with the rendered garment. |
| V5.2 | Evaluate diverse people, poses, lighting and outfits | Track failures by category, processing time and memory use. |
| V6 | Add video processing and temporal consistency | Review motion clips for flicker and drift. |
| V7 | Explore Lift4D for dynamic reconstruction | Measure view consistency, compute cost and model access requirements. |

## Training research

1. Complete the garment dataset download and verify mesh and pattern pairs before scaling training.
2. Benchmark VAE surface reconstruction and seam continuity on held-out garments.
3. Measure whether Flow DiT preserves garment identity and shape across different products.
4. Compare a trained garment representation with the current image warp before introducing a runtime dependency.

## Application and deployment

- Add an upload interface with side-by-side comparison and clear handling of personal photos.
- Profile model loading and GPU memory. Evaluate a production API with bounded concurrency, request isolation and output retention controls.
