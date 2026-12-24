# BuildRome — Roadmap and Engineering Log

> Living project record. Update this file after every meaningful inspection, decision, code change, test, or run. The Activity Log is append-only: add new dated entries; do not silently rewrite historical entries. Record what was actually done, what was observed, exact source revisions, test evidence, and unresolved questions. Never mark a task complete without evidence.

## 1. Project goals

### Primary goal

Run the BuildRome single-image scene reconstruction pipeline locally on the user's NVIDIA RTX 5070 Ti (16 GB VRAM, 32 GB system RAM) using the existing Ubuntu/Conda environment, and produce a valid scene mesh/GLB from `~/3D/village.jpg`.

### End goal

Produce a **fully textured** 3D scene suitable for use in a game. This is broader than merely making BuildRome's current geometry-only GLB export succeed. Keep geometry reconstruction, mesh export, and texturing as separate tracked milestones.

### Constraints and working rules

- Do not edit the user's local working tree unless a specific change has been reviewed and approved.
- Do not apply Espalier's TRELLIS.2 patch wholesale. Port only changes whose target code and behavior have been compared against BuildRome.
- Prefer read-only source inspection and small, reversible changes. Preserve backups and record exact diffs.
- Do not install, download, delete, or replace dependencies/checkpoints without first validating necessity, compatibility, disk/RAM/VRAM impact, and approximate download size. Warn before any likely download above 100 MB.
- Do not repeat the completed HunyuanWorld experiment.
- The GitHub fork is the clean upstream comparison baseline. The user's local BuildRome checkout has a separate local DINOv3 path edit; do not mistake it for upstream source.

## 2. Repositories and baselines

| Purpose | Repository | Upstream |
|---|---|---|
| Working comparison fork | https://github.com/studkrevedko-prog/BuildRome | https://github.com/Applied-Intuition-Open-Source/BuildRome |
| Memory-patch reference fork | https://github.com/studkrevedko-prog/espalier | https://github.com/overyonder/espalier |

- Default branch checked: `main` for both forks.
- BuildRome local checkout (reported by user): commit `bf23d0244ceb53ce9fb6f64d309b5180fa4ef092`, branch `main`, tracking `origin/main`.
- Local checkout status at that inspection: modified `inference/models.py`; untracked backup `inference/models.py.before_dino_local_20261224_014343`. The local edit points DINOv3 to an already downloaded local snapshot. It is not part of the clean GitHub fork baseline.
- The BuildRome fork's two checked core files match the upstream repository by blob SHA:
  - `build_rome/models/sc_vaes/sparse_unet_vae.py`: `028d818138b2166a2dbce6330056263b7893d937`
  - `build_rome/modules/norm.py`: `2888283bac8d51fd765cc51e2ed3f9738160a2ea`
- Espalier patch reference: `patches/trellis2.patch`, blob SHA `ad543afab2750983fdfd9aea8f7dea43b679a55d`.

## 3. Environment and reproduction baseline

- OS: native Ubuntu 26.04.1 LTS.
- GPU: NVIDIA RTX 5070 Ti, 16 GB VRAM (16,303 MiB reported).
- System RAM: 32 GB.
- BuildRome Conda environment: Python 3.10, PyTorch 2.8.0+cu128, CUDA 12.8.93.
- Existing BuildRome CUDA extensions/imports were reported working: flash-attn, nvdiffrast, cumesh, flex_gemm, o_voxel.
- Input: `~/3D/village.jpg`, 1376×768.
- Existing local checkpoints: `checkpoints/ss_delta.safetensors` (~439 MB), `checkpoints/slat_delta.safetensors` (~252 MB); MoGe-3 pack at `checkpoints/village_moge3.npz`.
- Existing first-run OOM: during `joint_decode_shape()`, in `SparseUnetVaeDecoder.forward()` at a `torch.layer_norm` operation. PyTorch reported a 1.40 GiB allocation failure with roughly 1.0–1.2 GiB free; process VRAM use was roughly 13.5–13.8 GiB.
- Repeating with `--max-inflated-voxels 80000` and then `40000` still followed the unchunked decoder path. The pipeline's 44,047-token log is not the same quantity as merged `joint_slat.coords.shape[0]`; do not keep guessing this threshold.

## 4. Source comparison findings (2026-12-24)

### 4.1 Decoder structure: BuildRome vs Espalier patch

BuildRome's `SparseUnetVaeDecoder` has the same essential inference sequence targeted by Espalier:
1. `from_latent` projection and cast to decoder dtype.
2. Iterate stages in `self.blocks`, applying regular blocks and the final upsampling block per stage.
3. Cast to input dtype.
4. Apply final `F.layer_norm(h.feats, h.feats.shape[-1:])`.
5. Apply `output_layer`.

BuildRome has an additional training-only `subs_gt` collection and training return tuple. Its inference branch otherwise has the same `return_subs` behavior. Espalier's `forward_tiled` is therefore a plausible adaptation, but it is not yet proven safe for BuildRome's actual decoder configuration.

Relevant BuildRome block classes present:
- `SparseResBlock3d`
- `SparseResBlockDownsample3d`
- `SparseResBlockUpsample3d`
- `SparseResBlockS2C3d`
- `SparseResBlockC2S3d`
- `SparseConvNeXtBlock3d`
- `SparseUnetVaeEncoder`
- `SparseUnetVaeDecoder`

Espalier's patch changes:
- `SparseResBlockS2C3d`: computes the skip connection before deleting the wide intermediate `x`. This is an encoder/downsampling optimization; it is not currently identified as the direct cause of the observed decoder OOM.
- `SparseConvNeXtBlock3d`: chunks the per-voxel MLP during inference. This class exists in BuildRome with matching high-level structure; adaptation is plausible and should be considered separately from spatial tiling.
- `SparseUnetVaeDecoder`: adds `forward_tiled`, configurable via `TRELLIS_DECODE_TILE`, `TRELLIS_DECODE_TILE_MARGIN`, and `TRELLIS_DECODE_TILE_SPLIT`. This is the main candidate for the current final-normalization/decoder activation OOM.
- The patch uses tile cores and halos, executes early stages globally, runs later stages per tile, and retains only each tile's owned output region.

Important unresolved compatibility checks before porting:
- Read the actual pretrained decoder configuration used by BuildRome (number of stages, block types, channels, and upsampling sequence). The reference patch's default split and halo were validated for its own TRELLIS.2 model configuration; do not assume the same halo is sufficient for BuildRome.
- Confirm the precise coordinate scale and `_scale` semantics through BuildRome's sparse tensor implementation.
- Confirm that BuildRome's active decoder is in eval mode and that the direct `SparseUnetVaeDecoder.forward(decoder, ...)` call in joint decode reaches the new tiled branch.
- Confirm output coordinates, features, subdivisions, and mesh equivalence for a one-tile run before using smaller tiles.
- Check empty/degenerate tile handling, boundary ownership, and whether the tile halo covers the full receptive field of the configured later stages.
- BuildRome's SLat decoder is set to resolution 1024 in `inference/stages.py`; the issue report's 1536-cascade measurements are useful evidence, not a direct guarantee for this 1024 BuildRome pipeline.

### 4.2 Layer normalization

BuildRome's `LayerNorm32.forward()` casts the entire input feature tensor to FP32, applies `nn.LayerNorm`, then casts back. Espalier adds inference-only row chunking for 2-D tensors above 16 Mi elements.

However, BuildRome's decoder also has a separate final `F.layer_norm(h.feats, ...)` call. The observed traceback reaches `torch.layer_norm` from the decoder forward; chunking only `LayerNorm32` would not address this final full-tensor operation. Spatial tiling naturally bounds this final operation per tile. A separate chunked implementation of the final LayerNorm could be evaluated as a lower-risk fallback, but it still would not bound the preceding high-resolution sparse-convolution activations.

### 4.3 BuildRome joint decode and why the current CLI cap did not activate

- `inference/stages.py` calls `joint_decode_shape()` for the SLat mesh.
- `build_rome/pipelines/joint_decode.py` merges per-window SLat tensors and has its own spatial grouping path.
- The grouping decision depends on the actual merged coordinate count and/or chunk count, not the logged aggregate token count.
- The user's two attempts with caps 80,000 and 40,000 both reached the unchunked `SparseUnetVaeDecoder.forward` line. This proves those values did not activate grouping for that run; it does not establish the exact merged coordinate count.
- Next diagnostic: record `joint_slat.coords.shape[0]`, `len(slats)`, and the branch decision immediately before the decoder call, without changing algorithmic behavior. Then determine whether the existing group path can be made to activate safely or whether decoder-level tiling is required.

### 4.4 Espalier patch sections that are not immediate decoder fixes

The patch also modifies:
- `FlexiDualGridVaeDecoder.forward` to release decoded tensors before mesh extraction.
- O-Voxel flexible dual-grid extraction to process voxel/quad work in chunks.
- O-Voxel GLB postprocessing/remeshing and texture-related pipeline memory lifecycle.
- TRELLIS.2's shape/texture pipeline to release subdivision caches and intermediate tensors.

BuildRome's active inference path differs: `run_slat_stage()` calls its custom `joint_decode_shape()`, then `Mesh.fill_holes()`; it does not follow TRELLIS.2's `decode_shape_slat()` + texture decoder sequence. Therefore these additional hunks must be mapped individually and should not be transplanted merely because their filenames look related. O-Voxel extraction/postprocess changes may become relevant if a later run fails during mesh extraction or GLB export.

### 4.5 Important scope correction: current BuildRome GLB is geometry-only

The inspected `inference/pipeline.py`:
- `scene_to_trimesh()` creates each `trimesh.Trimesh` from only `m.vertices` and `m.faces`.
- No UV coordinates, texture images, base-color maps, roughness/metallic maps, or PBR material are assigned in that export path.
- `SceneOutput.save()` writes `scene.glb` via that geometry-only scene conversion.

Thus successful BuildRome execution is a geometry milestone, not completion of the user's fully textured-scene goal. Texturing needs a separate technical evaluation and roadmap item.

## 5. External evidence

- Microsoft TRELLIS.2 issue #188: https://github.com/microsoft/TRELLIS.2/issues/188
  - Reports an RTX 5070 Ti 16 GB test using PyTorch 2.8 + CUDA 12.8.
  - A community contributor reports that spatially tiling the last two decoder stages (256-voxel cores, 8-voxel margins) reduced the decoder peak to about 11.4 GB and completed a 1536 pipeline. A one-tile run matched the untiled output; smaller tiles showed minor numerical differences.
  - This is encouraging hardware-specific evidence, but it is not a BuildRome validation.
- Espalier source and patch: https://github.com/overyonder/espalier and https://github.com/overyonder/espalier/blob/main/patches/trellis2.patch
- Espalier write-up: https://over-yonder.tech/games/espalier/
- Official TRELLIS.2 repository: https://github.com/microsoft/TRELLIS.2

## 6. Work plan and task status

### A. Baseline and source audit
- [x] Confirm both GitHub forks exist under `studkrevedko-prog`.
- [x] Confirm BuildRome fork core source files match upstream blob SHAs.
- [x] Inspect Espalier's `patches/trellis2.patch`.
- [x] Compare BuildRome decoder, block classes, normalization, joint decode, and inference call path at source level.
- [x] Identify that BuildRome's current GLB export is geometry-only.
- [x] Inspect the exact runtime decoder configuration from the local cached model config (not a runtime-loaded model): `FlexiDualGridVaeDecoder`, resolution 256 in JSON then set to 1024 by BuildRome, channels `[1024,512,256,128,64]`, blocks `[4,16,8,4,0]`, all `SparseConvNeXtBlock3d`, all upsamplers `SparseResBlockC2S3d`, FP16.
- [x] Inspect BuildRome's sparse tensor coordinate/cache semantics needed by tiling: `SparseTensor` stores `_scale` and `_spatial_cache`; `replace()` preserves both; a newly tiled tensor must copy `_scale`; spatial caches are coordinate-specific and should be recomputed.
- [x] Record exact merged joint-SLat coordinate count and grouping decision from a read-only diagnostic.

### B. Memory-safe decoder adaptation
- [ ] Decide whether to adapt `forward_tiled`, use the existing joint spatial-group path, or combine them.
- [ ] Create an isolated experimental branch in the BuildRome fork; keep `main` as the clean comparison baseline.
- [ ] Port the smallest decoder-only change with environment-controlled opt-in, disabled by default.
- [ ] Add CPU/unit tests for tile partitioning, ownership, boundary coverage, and empty tiles where feasible.
- [ ] Validate a one-tile equivalence test against the original decoder.
- [ ] Validate smaller tiles and record numerical differences.
- [ ] Run the village image on the RTX 5070 Ti while monitoring VRAM, RAM, and output integrity.
- [ ] Only after decoder success, assess O-Voxel extraction, `fill_holes`, and export memory.

### C. End-to-end geometry output
- [ ] Produce a valid `scene.glb` from `village.jpg`.
- [ ] Inspect scene scale, orientation, camera placement, mesh completeness, and visible artifacts.
- [ ] Preserve run parameters, logs, resource measurements, and output file sizes.

### D. Textured-scene goal
- [ ] Identify a compatible local/free texturing path for BuildRome geometry.
- [ ] Determine whether the path can produce UVs and embedded PBR materials in GLB.
- [ ] Validate memory requirements against the 16 GB GPU and 32 GB RAM.
- [ ] Produce and inspect a textured GLB; only then mark the end goal complete.

## 7. Change-control policy

- Keep `main` as a clean upstream mirror plus this roadmap unless the user explicitly chooses otherwise.
- Put experiments on a separate branch with descriptive names.
- Before each edit: record target file SHA, exact intended change, expected memory effect, and risks.
- After each edit: inspect diff, run focused tests, compare outputs, and record commit SHA.
- Do not mix unrelated O-Voxel/export/texturing changes into the decoder patch.
- Never report a run or test as successful unless its actual output is available.

## 8. Activity Log (append-only)

### 2026-12-24 — Initial GitHub fork verification and source comparison
1. Received confirmation that the user created forks named `BuildRome` and `espalier`.
2. Queried GitHub for `studkrevedko-prog/BuildRome`, `studkrevedko-prog/espalier`, and both upstream repositories. Confirmed the user forks are visible on GitHub.
3. Retrieved BuildRome's `sparse_unet_vae.py` and `norm.py` from both the user fork and upstream. Blob SHAs matched exactly:
   - `028d818138b2166a2dbce6330056263b7893d937`
   - `2888283bac8d51fd765cc51e2ed3f9738160a2ea`
4. Retrieved `build_rome/pipelines/joint_decode.py`, `inference/stages.py`, `inference/pipeline.py`, and `build_rome/models/sc_vaes/fdg_vae.py` from the BuildRome fork.
5. Retrieved `patches/trellis2.patch` from Espalier (blob SHA `ad543afab2750983fdfd9aea8f7dea43b679a55d`) and inspected its changed paths and decoder/norm/pipeline hunks.
6. Compared the decoder control flow and relevant block definitions. Found that BuildRome has a close structural match for the Espalier tiled-decoder strategy, but the actual model stage configuration and halo validity remain unverified.
7. Confirmed the user's previous `--max-inflated-voxels` attempts did not activate the joint-decode grouped path; exact merged coordinate count remains unknown.
8. Inspected BuildRome's inference export: `scene_to_trimesh()` uses vertices and faces only; the current `scene.glb` export path does not assign UVs or PBR textures.
9. Searched the current Microsoft TRELLIS.2 OOM report #188. It contains a community report of successful 5070 Ti 16 GB decoding with spatial tiling, but that report is not a BuildRome test.
10. No local files, checkpoints, environments, or dependencies were changed. No code patch was applied in either fork. This roadmap is the first file created for project tracking.

### Next entry
Append the next dated entry after inspecting the runtime decoder configuration and sparse tensor implementation. Record all commands requested from the user and their actual outputs, if any.

### 2026-12-24 — Follow-up: decoder configuration path and sparse tensor semantics
11. Inspected `build_rome/models/__init__.py`. `models.from_pretrained(path)` resolves a sibling `.json` config and `.safetensors` weights file, constructs the class from `config["name"]` and `config["args"]`, then loads the weights. This gives us a read-only way to identify the exact decoder stage configuration from the already cached JSON; no model load or weight download is required.
12. Confirmed the active SLat decoder identifier in upstream `inference/models.py`: `microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16`. `inference/stages.py` loads this decoder and calls `set_resolution(1024)`.
13. Inspected BuildRome's `SparseResBlockC2S3d`: it uses `SparseChannel2Spatial(2)`, returns `(h, subdiv)` when `pred_subdiv=True`, and accepts guided subdivisions when `pred_subdiv=False`. This matches the broad stage/upsampling API expected by Espalier's `_run_stage`, but the actual model configuration and tile output alignment still need validation.
14. Inspected `build_rome/modules/sparse/basic.py` (blob SHA `3ba36b8470cc9cb531a37060beb177a67656b43b`). `SparseTensor` stores `_scale` and spatial caches; `replace()` preserves both; `clear_spatial_cache()` resets caches. Espalier's tile code creates new sparse tensors from filtered coordinates and explicitly copies `_scale`, which is necessary. Still verify the active backend's behavior and output coordinate/scale equivalence in a one-tile test.
15. No code was changed. No tests were performed. The next required evidence is the small local JSON config for `shape_dec_next_dc_f16c32_fp16`, followed by the actual merged SLat coordinate count and grouping decision from a diagnostic run.

### 2026-12-24 — Private local snapshot and exact decoder configuration
16. User created private repository `studkrevedko-prog/BuildRome-local` and pushed the checkout's current `main` HEAD. The local `git commit` for `inference/models.py` failed because `user.name` / `user.email` were unset; the shell continued and `gh repo create --push` pushed the previous HEAD. GitHub confirms `BuildRome-local/main` currently has the original DINO constant and does not include the local DINO snapshot path. The backup file was not pushed. Do not assume the remote mirrors all local working-tree changes.
17. User inspected the already cached config at `~/.cache/huggingface/hub/models--microsoft--TRELLIS.2-4B/snapshots/af44b45f2e35a493886929c6d786e563ec68364d/ckpts/shape_dec_next_dc_f16c32_fp16.json`. It declares `FlexiDualGridVaeDecoder`, resolution 256, model channels `[1024, 512, 256, 128, 64]`, latent channels 32, blocks `[4, 16, 8, 4, 0]`, all block types `SparseConvNeXtBlock3d`, all four upsamplers `SparseResBlockC2S3d`, and FP16. BuildRome's `load_slat_models()` changes decoder resolution to 1024; with four upsampling stages, the input lattice is 64.
18. Read `FlexiDualGridVaeDecoder`: it subclasses `SparseUnetVaeDecoder`; its constructor fixes output channels to 7 and its `forward()` wraps the base decoder with mesh extraction. However BuildRome's `joint_decode_shape()` deliberately calls `SparseUnetVaeDecoder.forward(decoder, ...)` directly and then performs its own channel extraction and `flexible_dual_grid_to_mesh()`. Therefore an opt-in tiled branch added to the base `SparseUnetVaeDecoder.forward()` would be reached by the actual joint decode call; the Espalier FDG wrapper memory-release hunk would not be used by this custom path.
19. With five stages and `split=n-2=3`, Espalier's default tiled path would run stages 0–2 globally and tile stage 3 (four ConvNeXt blocks plus the final C2S upsampler) and stage 4 (zero blocks). Its default margin is 8 voxels at the stage-3 input lattice. This is a plausible starting configuration, not yet validated for BuildRome's exact receptive field or numerical equivalence.
20. Confirmed the joint decode grouping logic: `voxel_cap_active` is based on merged `joint_slat.coords.shape[0]`; the diagnostic must log that exact count and `len(slats)` immediately after `_merge_chunk_slats()`. The user's logged 44,047 tokens is a sum before merge and is not a substitute. `_make_groups()` uses the inflated AABB count when deciding recursive grouping.
21. Confirmed the sparse tensor constructor initializes `_scale` and `_spatial_cache`; the Espalier tile implementation's explicit `t._scale = h._scale` is necessary. A fresh tile does not inherit parent spatial caches, which is appropriate because those caches are coordinate-specific and must be rebuilt. Need still verify active backend and C2S/ConvNeXt receptive field, and one-tile output equivalence.
22. No source code or local files were modified in this comparison. No model weights were loaded or downloaded. The next step is read-only inspection of the precise block forward/receptive-field behavior and then a minimal diagnostic print of merged coordinate count/grouping branch; do not port a patch yet.

### 2026-12-24 — Decoder block receptive-field comparison
23. Inspected the exact BuildRome block implementations used by the cached decoder config. Each `SparseConvNeXtBlock3d` has one sparse 3×3×3 convolution followed by per-voxel normalization/MLP and residual addition. Each `SparseResBlockC2S3d` has a 3×3×3 convolution before `SparseChannel2Spatial(2)`, then another 3×3×3 convolution after upsampling, with a pointwise subdivision prediction. For the configured final tiled stage (four ConvNeXt blocks plus one C2S upsampler), the nominal spatial receptive-field radius measured on the tile-input lattice is approximately 4 + 1 + 0.5 = 5.5 voxels. Espalier's default margin 8 is therefore plausibly sufficient, with roughly 2.5 voxels of nominal margin; this remains an estimate until a one-tile equivalence test and boundary-focused test are run.
24. The default tile split arithmetic is confirmed: with 5 stages and split 3, the output-to-tile-input coordinate factor is `2 ** (5 - 1 - 3) = 2`; Espalier maps output coordinates back to tile-input ownership using floor division by this factor. The final stage index 4 has zero blocks. The ownership mapping is structurally consistent with the four configured C2S upsamplers.
25. No edits or tests were performed. The proposed next change remains a diagnostic-only log of merged coordinate count, chunk count, cap values, and `use_chunked` immediately after the merge in `joint_decode_shape()`. The tiled decoder patch should remain separate and opt-in; first establish whether the existing grouping path failed to activate simply because the merged coordinate count was below 40,000.

### 2026-12-24 — Local snapshot synchronized; diagnostic-only branch prepared
26. User configured repository-local Git author identity, committed the DINOv3 local snapshot path as commit `babc718`, and pushed it to `BuildRome-local/main`. Remote `inference/models.py` now contains the exact local snapshot path; blob SHA `884cdd187c4b8a75c1468128f5cdae3beb4fb9aa`. The backup remains untracked locally and was not pushed.
27. Created isolated branch `diagnostics/joint-decode-count` from the synchronized `main` and added an opt-in diagnostic to `build_rome/pipelines/joint_decode.py`. When `BUILDROME_DIAG_JOINT_DECODE=1`, it prints source chunk count, per-chunk voxel counts, merged unique voxel count, both grouping caps, each cap's activation state, final `use_chunked`, decoder resolution, and `R_in`. Default behavior/output remains unchanged when the environment variable is absent. The patch only adds logging; no model behavior or thresholds are changed.
28. Diagnostic branch commit: `b65a0d9af4f1b1624ebb9b5d87dbd2ccc8becaed`; changed file blob `e876903f072fbc95fc0237bd259e77df22c4014f`. Confirmed the file already imports `os`; no new dependency is required. No local tests or GPU run have been performed by the assistant.
29. Next: user fetches and checks out `local/diagnostics/joint-decode-count`, runs `py_compile`, then repeats the previous village inference with `BUILDROME_DIAG_JOINT_DECODE=1` and the same 40,000 cap. Capture the diagnostic line even if the subsequent decoder OOMs. Use the measured merged count and booleans to decide whether existing spatial grouping can solve the issue or whether decoder-level tiling is required.

### 2026-12-24 — Runtime joint-SLat grouping diagnostic
30. User ran the diagnostic branch with `BUILDROME_DIAG_JOINT_DECODE=1` and `--max-inflated-voxels 40000`. The log reported 5 chunks, source voxel counts `[10291, 14816, 6230, 11482, 1228]`, and 38,756 merged unique voxels. Since 38,756 is below 40,000, `voxel_cap_active=False`; `max_chunks_per_group=None`, `chunk_cap_active=False`, and `use_chunked=False`. The decoder therefore took the original full-scene path and reproduced the CUDA OOM in `SparseUnetVaeDecoder.forward()` / `LayerNorm32`. This confirms the prior 40,000 attempt never exercised grouped decoding; it does not disprove grouping.
31. Read the exact `_make_groups()` implementation. The global merged-count comparison activates the grouped path; then recursive longest-axis median bisection uses the actual voxel count inside each group's AABB inflated by `overlap_r_in` (default 16). Groups with one chunk are terminal. This is the relevant memory governor, distinct from the pre-merge 44,047-token sum.
32. Next experiment: rerun with `--max-inflated-voxels 30000` and the same diagnostic environment variable. The observed 38,756 merged voxels guarantee that this activates grouping. Record the printed group sizes and inflated counts; then determine whether group decoding completes or OOMs. This changes only a runtime threshold; no model weights or source behavior are changed. No downloads are required.

### 2026-12-24 — Grouped decode still OOM; isolated MLP chunking experiment
33. User reran inference with `--max-inflated-voxels 30000`. The diagnostic confirmed `merged_voxels=38756`, `voxel_cap_active=True`, and `use_chunked=True`. The grouping algorithm produced 2 groups with chunk sizes `[2, 3]` and inflated input counts `[25056, 20025]`. The first group's decoder still OOMed, now inside `SparseConvNeXtBlock3d.mlp` at `SiLU` while allocating 1.88 GiB. Thus external chunk grouping is active but a group's internal decoder activations remain too large.
34. Inspected the exact failing block and Espalier's TRELLIS.2 patch. `SparseConvNeXtBlock3d` applies a per-voxel MLP with a 4×-wide hidden layer; the MLP has no cross-voxel operations, so its row dimension can be processed in independent chunks without changing sparse coordinates or convolution neighborhoods. This is a smaller, more targeted first intervention than spatially tiling the whole decoder. Espalier also contains spatial decoder tiling, but that is deferred until MLP chunking is tested.
35. Created isolated branch `fix/chunked-decoder-mlp` from `diagnostics/joint-decode-count` and committed an opt-in inference-only MLP chunking change to `build_rome/models/sc_vaes/sparse_unet_vae.py`: commit `1e4312c7d0c03a907b5a13c086da2c5843bbfd08`, blob `9f2277972725244e6781171b746ac8600d359f50`. New environment variable `BUILDROME_MLP_CHUNK_SIZE` defaults to `0` (disabled); when set to a positive integer and in eval mode, the block runs its MLP on feature-row chunks and concatenates the outputs. Default behavior is unchanged. This does not spatially tile the decoder and does not change training behavior. No local compile, numerical-equivalence test, or GPU run has been performed by the assistant.
36. Next: fetch/check out `local/fix/chunked-decoder-mlp`, run `py_compile`, then retry the same inference with `BUILDROME_MLP_CHUNK_SIZE=4096`, `BUILDROME_DIAG_JOINT_DECODE=1`, and `--max-inflated-voxels 30000`. If MLP OOM is resolved but a later stage still OOMs, record the new traceback before considering spatial tiling. No downloads are required.

### 2026-12-24 — MLP chunking passes; sparse upsampling convolution is the next memory limit
37. User ran the isolated MLP-chunking branch with `BUILDROME_MLP_CHUNK_SIZE=4096`, diagnostic enabled, and `--max-inflated-voxels 30000`. The run passed the previous `SparseConvNeXtBlock3d.mlp` / SiLU OOM and advanced to `SparseResBlockC2S3d._forward()`, where `conv1` attempted to allocate its sparse-convolution output `torch.empty((N, Co), ...)` and failed while requesting 1.88 GiB (GPU free 1.45 GiB; PyTorch allocated 10.66 GiB, reserved-but-unallocated 2.35 GiB). Thus MLP row chunking is effective for its original bottleneck, but does not reduce the large intermediate produced by the channel-to-spatial upsampling block.
38. The grouped decode still has two groups with inflated counts 25,056 and 20,025. `_make_groups()` recursively bisects multi-chunk groups when the inflated count exceeds the cap, but a single-chunk group is terminal even if it exceeds the cap. Next low-risk test: keep MLP chunking at 4096 and lower `--max-inflated-voxels` from 30,000 to 15,000, so multi-chunk groups are split down to single-chunk leaves. Capture the resulting group sizes/counts and traceback. This is only a runtime threshold change; no downloads required. If a singleton still OOMs, the current chunk grouping cannot subdivide that source chunk, and the next design step must target the C2S sparse convolution itself (not further MLP chunking).

### 2026-12-24 — Smaller groups advance to final decoder normalization
39. User reran the MLP-chunked inference with `--max-inflated-voxels 15000`. Grouping produced four groups with sizes `[1, 1, 1, 2]` and inflated counts `[15661, 17458, 12418, 12888]`. As expected, singleton groups can exceed the cap because `_make_groups()` cannot bisect a single chunk.
40. The run passed the previously failing sparse C2S convolution and reached the final `F.layer_norm(h.feats, h.feats.shape[-1:])` in `SparseUnetVaeDecoder.forward()`, where it OOMed requesting 1.16 GiB with 808.81 MiB globally free; PyTorch reported 11.74 GiB allocated and 1.94 GiB reserved-but-unallocated. This is further progress, but the log alone does not prove whether the remaining failure is allocator fragmentation or the true peak live-memory requirement.
41. Next no-code diagnostic: repeat the same command with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` set before Python starts, retaining MLP chunk size 4096 and the 15,000 group cap. This tests PyTorch's documented allocator strategy against the substantial reserved-but-unallocated pool. No downloads or source changes. If the same final LayerNorm allocation still fails, implement a narrowly scoped inference-only chunked final LayerNorm (prefer in-place row-chunk replacement to avoid concatenating another full-size output tensor), then validate numerical equivalence on a small tensor before another GPU run.

### 2026-12-24 — Expandable allocator advances through two bands; OOM moves to C2S normalization
42. User repeated the inference with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `BUILDROME_MLP_CHUNK_SIZE=4096`, diagnostic enabled, and `--max-inflated-voxels 15000`. This run passed the previously failing final decoder `F.layer_norm` and completed mesh decoding/postprocessing for:
   - Band 1 (x1.31636): 11,646,974 vertices and 22,769,462 faces merged; `fill_holes` added 453,156 faces; simplification reduced 23.2M to 5.74M faces.
   - Band 2 (x2): 4,048,675 vertices and 8,190,472 faces merged; `fill_holes` added 89,874 faces; simplification reduced 8.3M to 1.92M faces; 33,642 faces inside nearer bands were dropped.
43. Band 3 (x4) activated grouped decoding with source voxel counts `[2618, 17432, 6995, 12396, 1409]`, 33,731 merged voxels, and four groups with inflated counts `[7550, 18857, 16479, 14256]`. The first group decoded successfully to 939,109 vertices and 1,838,635 faces. The next group then failed inside `SparseResBlockC2S3d._forward()` at `self.norm2(h.feats)`, specifically while `manual_cast` attempted to cast the normalization output back to the input dtype. PyTorch could not allocate 746 MiB with 313.31 MiB free; it reported 14.01 GiB allocated and only 168.27 MiB reserved-but-unallocated. The allocator experiment therefore moved the failure past the final decoder LayerNorm and through two full bands; this traceback is a new, later peak, not evidence that the allocator flag failed.
44. Current diagnosis: MLP chunking bounds the per-voxel MLP activation, and expandable segments allowed earlier decode groups to complete, but neither bounds the large feature tensor created within a C2S upsampling block. The failing allocation is in `norm2`'s dtype conversion, not the final decoder LayerNorm. Do not simply add more row chunking to the final LayerNorm; the next investigation must inspect `SparseResBlockC2S3d`, `LayerNorm32.forward()`, `manual_cast()`, and the lifetime/shape/dtype of `h.feats` around `norm2`. Then decide whether inference-only chunking of that normalization/cast can reduce peak memory without duplicating the full tensor, or whether the C2S convolution itself needs spatial/voxel tiling. No source changes or downloads were made in this run; no GLB export was reached.


### 2026-12-24 — C2S normalization memory path inspected
45. Inspected the active experimental branch `BuildRome-local/fix/chunked-decoder-mlp` at the user's tested source revisions: `sparse_unet_vae.py` blob `9f2277972725244e6781171b746ac8600d359f50`, `norm.py` blob `2888283bac8d51fd765cc51e2ed3f9738160a2ea`, and `utils.py` blob `90f0cf6b4a554048bd3b8c11b02e7c1bbaf7bcf7`. The traceback's `norm2` is a `LayerNorm32(out_channels, elementwise_affine=False)` in `SparseResBlockC2S3d`. Its forward path converts the entire FP16 feature matrix to FP32, computes a full FP32 LayerNorm output, then casts the full result back to FP16. The failure occurs specifically on this last cast (`manual_cast(o, x_dtype)` → `tensor.type(dtype)`). This makes a large transient-memory peak in normalization/casting plausible; the allocator report (14.01 GiB allocated, only 168 MiB reserved-but-unallocated) does not suggest substantial allocator fragmentation.
46. `SparseResBlockC2S3d` performs `conv1` with 8× output channels, then `SparseChannel2Spatial(2)` expands the sparse spatial rows and returns to the target channel width before `norm2`. The normalization is row-independent across the sparse voxel dimension. A narrowly scoped candidate is opt-in row-chunked `LayerNorm32` for 2-D sparse feature matrices: preallocate the final output in the original dtype, compute FP32 LayerNorm for bounded row slices, cast each slice, and write it into the corresponding output slice. This avoids holding full-size FP32 input, FP32 output, and FP16 cast output simultaneously. It must preserve affine parameters and default behavior when disabled; test numerical equivalence on CPU/small tensors (affine and non-affine, FP16 input where supported) before the next GPU run. Do not change the sparse convolution or spatial grouping yet. No source changes or tests were made during this inspection.


### 2026-12-24 — Port Espalier's row-chunked LayerNorm32 strategy
47. Rechecked Espalier's actual `patches/trellis2.patch` (blob `ad543afab2750983fdfd9aea8f7dea43b679a55d`). It contains a directly relevant `LayerNorm32.forward()` change: under no-grad inference, for 2-D tensors normalized over one feature dimension and above 16 Mi elements, it processes independent rows in bounded chunks, preallocates `torch.empty_like(x)`, and writes each FP32-normalized chunk into the original-dtype output. This is the same class and failing call site as BuildRome's `SparseResBlockC2S3d.norm2`; unlike Espalier's separate final `F.layer_norm` change, this hunk directly addresses the current traceback. Source evidence: https://github.com/overyonder/espalier/blob/main/patches/trellis2.patch and https://over-yonder.tech/games/espalier/.
48. Verified `BuildRome-local/fix/chunked-decoder-mlp` branch head before editing: `1e4312c7d0c03a907b5a13c086da2c5843bbfd08`. Verified target `build_rome/modules/norm.py` blob SHA `2888283bac8d51fd765cc51e2ed3f9738160a2ea` and confirmed it matches the expected unchunked `LayerNorm32` implementation.
49. Ported only the row-chunked `LayerNorm32` optimization into `build_rome/modules/norm.py`, adapted as opt-in via `BUILDROME_LAYERNORM_CHUNK_ELEMENTS` (default `0`, so the default code path is unchanged). It activates only when the variable is positive, gradients are disabled, input is 2-D, normalization has one trailing dimension, and the matrix exceeds the configured element threshold. It preallocates an output in the input dtype and writes each FP32 LayerNorm result directly into its corresponding output rows. No coordinates, sparse convolution, subdivisions, mesh extraction, or weights are changed. Commit: `3c88a7e534fb18e5e6ac82969ca65fb5d93ed302`; new blob SHA `b753d04019ee82722da588ffec8d050d124f7604`.
50. Inspected the GitHub commit diff and confirmed the only changed file is `build_rome/modules/norm.py`, with the original full-tensor path retained verbatim as fallback. No tests or GPU inference have yet been run on this patch. Next: user fetches the commit, runs a small numerical-equivalence test (chunked vs unchunked LayerNorm32, including FP16), then reruns the village pipeline with `BUILDROME_LAYERNORM_CHUNK_ELEMENTS=16777216`, retaining `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `BUILDROME_MLP_CHUNK_SIZE=4096`, diagnostic logging, and the 15,000 cap. No downloads required.


### 2026-12-24 — LayerNorm chunking passes; OOM moves to sparse-convolution neighbor-map construction
51. User reran the village pipeline with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `BUILDROME_MLP_CHUNK_SIZE=4096`, `BUILDROME_LAYERNORM_CHUNK_ELEMENTS=16777216`, diagnostic logging, and `--max-inflated-voxels 15000`. The run passed the previous `SparseResBlockC2S3d.norm2` / `LayerNorm32` failure. Bands 1 and 2 completed; band 3's first group also decoded successfully.
52. In band 3, the next group failed in `SparseResBlockC2S3d.conv2`, inside FlexGEMM's `SubMConv3dFunction._compute_neighbor_cache()` at `neighbor_map_post_process_for_masked_implicit_gemm_1(neighbor_map)`. The failed allocation was 356 MiB with 289.38 MiB free; PyTorch reported 14.09 GiB allocated and 104.81 MiB reserved-but-unallocated. This is a new sparse-convolution neighborhood/cache peak, not a LayerNorm failure; the allocator report again does not indicate a large fragmentation pool.
53. Re-fetched Espalier's current `patches/trellis2.patch` from `overyonder/espalier`; blob SHA remains `ad543afab2750983fdfd9aea8f7dea43b679a55d`. The patch contains `SparseUnetVaeDecoder.forward_tiled()`: it executes early stages globally, partitions the later-stage input coordinates into spatial tile cores plus a halo, runs the remaining stages independently per tile, and keeps only output voxels owned by each core. Its defaults are controlled by `TRELLIS_DECODE_TILE`, `TRELLIS_DECODE_TILE_MARGIN`, and `TRELLIS_DECODE_TILE_SPLIT`; the reference defaults split at `n - 2` and use an 8-voxel margin. The Espalier write-up explains that this is intended to bound high-resolution sparse-convolution activations and their neighborhood data structures, which is directly relevant to the current FlexGEMM neighbor-cache OOM. Sources: https://github.com/overyonder/espalier/blob/main/patches/trellis2.patch and https://over-yonder.tech/games/espalier/.
54. Re-fetched BuildRome-local experimental branch `fix/chunked-decoder-mlp`. Confirmed `sparse_unet_vae.py` blob `9f2277972725244e6781171b746ac8600d359f50` and `norm.py` blob `b753d04019ee82722da588ffec8d050d124f7604`. BuildRome's `joint_decode_shape()` calls `SparseUnetVaeDecoder.forward(decoder, slat_g)` directly, bypassing the FlexiDualGrid wrapper; therefore an opt-in tiled branch in the base decoder's `forward()` would be reached by the actual inference path, and the existing joint-decode code would still perform its own seven-channel extraction and mesh conversion afterward. The configured decoder has five stages `[4,16,8,4,0]`; the previously analyzed `split=n-2=3` would keep stages 0–2 global and tile the four ConvNeXt blocks plus C2S upsampler in stage 3, followed by empty stage 4. The nominal halo estimate of 8 voxels remains plausible but must be validated rather than assumed.
55. Next: inspect BuildRome's exact sparse-tensor constructor/scale behavior and C2S subdivision-coordinate mapping against the Espalier implementation, then adapt only the decoder-level `forward_tiled` logic as an opt-in experimental change. First validate a one-tile run against the existing untiled decoder (coordinates and feature values), then test smaller tiles with boundary checks before another full village run. Do not change the current grouping algorithm, convolution kernels, or mesh extraction in the same patch. No downloads or local environment changes are required.


### 2026-12-24 — Reassessment: Espalier-2.1 is a complete object-to-asset pipeline, not merely a TRELLIS.2 patch
56. Re-read the current Espalier-2.1 README and orchestrator, rather than relying on the older narrow framing of `patches/trellis2.patch`. Current README describes a complete single-reference-image → game-ready textured object GLB pipeline: RMBG-2.0 cutout; Hunyuan3D-2.1 shape generation; GPU Dual Marching Cubes; Hi3D v1.0 refinement; CuMesh repair/decimation; UV unwrap; TRELLIS.2 shape-conditioned PBR base texture; 15-view projection painting; optional detail restoration. The CLI exports `model.glb`. The repo orchestrator source blob is `56cf006dd5548bcb3ec1402865813e3e425924e5`.
57. Confirmed the key distinction for the user's actual input/goal: Espalier is explicitly object-centric. Stage 1 removes the background with RMBG-2.0 (or accepts an alpha cutout); stage 2 generates one object shape; subsequent refinement, UV, and painting operate on that object. It is not a full street/village/environment scene reconstruction pipeline. Therefore its README's “game-ready asset” claim cannot be treated as evidence that it solves the user's village-scene requirement. BuildRome and Espalier are not direct substitutes: BuildRome targets scene reconstruction from a multi-window/depth-conditioned image, while Espalier targets a single foreground object asset.
58. Verified Espalier's advertised 16 GB support against its own per-stage RTX 5070 Ti measurements: RMBG-2.0 2.4 GiB; Hunyuan3D-2.1 shape 7.0 GiB; DMC extraction 4.2 GiB; Hi3D refinement 4.5 GiB; CuMesh reduction 3.8 GiB; UV 2.1 GiB; TRELLIS.2 PBR base texturing 11.9 GiB. Stages execute in isolated child processes to release CUDA contexts/weights between stages. These are author-reported measurements on an RTX 5070 Ti, not independent validation on this user's input.
59. Identified neural models and non-neural stages from current Espalier source: RMBG-2.0 (unless input already has alpha); Hunyuan3D-2.1 shape model; Hi3D v1.0 refinement model; TRELLIS.2-4B shape-conditioned PBR texturing model; DINOv3 ViT-L/16 image features; Real-ESRGAN x4plus for painting upscaling. Optional detail painter is Codex GPT-Image (default, requires Codex auth/plan endpoint) or FLUX.3 [klein] in a separate environment; `--paint none` skips this additional detail-painting stage but still runs TRELLIS.2 base PBR texturing. CuMesh, xatlas, diso/DMC, nvdiffrast, Vulkan baker, and BC7 encoding are processing/rendering tools, not additional generative neural models.
60. Installation audit: `install.sh` pins and clones TRELLIS.2, CuMesh, FlexGEMM, nvdiffrast, nvdiffrec, Hunyuan3D-2.1, and Hi3D; creates a separate Python 3.10 environment with PyTorch 2.8.0+cu128; compiles CUDA extensions and native Vulkan tools; downloads RealESRGAN weights and Hi3D/Hugging Face model files. It requires Linux, NVIDIA GPU with at least 16 GB VRAM, CUDA Toolkit 12.8+, compatible GCC, git, uv, Rust/Cargo, Vulkan/libpng/nlohmann-json development packages. README explicitly requires Hugging Face access approval for DINOv3 ViT-L/16 and RMBG-2.0. Optional FLUX installation adds another checkout/environment and NVFP4 weights. No installation, download, or local machine change was performed.
61. Hardware conclusion: the user's RTX 5070 Ti 16 GB and native Ubuntu/CUDA 12.8 meet Espalier's explicitly stated GPU/OS/CUDA baseline. The user's 32 GB system RAM is not validated by Espalier's README as a guaranteed sufficient minimum; do not claim this without a measured installation/run. Espalier's own stage peaks show a nominal VRAM fit with little headroom at the 11.9 GiB TRELLIS.2 stage, but per-stage process isolation is a deliberate part of its memory design.
62. Decision: pause further BuildRome decoder porting until the user chooses whether the target is (a) a single isolated object asset, for which Espalier-2.1 is a stronger direct candidate and likely avoids the need to keep adapting BuildRome, or (b) a complete village/street scene, for which Espalier-2.1 does not meet the output scope and BuildRome remains the more relevant of these two candidates. A hybrid workflow (BuildRome scene geometry plus separate UV/material/texturing) is a separate, unvalidated project. No code or environment was changed. Source references: https://github.com/overyonder/espalier; https://github.com/overyonder/espalier/blob/main/install.sh; https://github.com/overyonder/espalier/blob/main/espalier.py.


### 2026-12-24 — Espalier spatial tiling port to BuildRome (experimental; not runtime-validated)
63. Re-read the current `overyonder/espalier` `patches/trellis2.patch` and ported its `SparseUnetVaeDecoder.forward_tiled()` strategy into the matching BuildRome base class. The port is isolated on `BuildRome-local` branch `fix/spatial-tiled-decoder`, based on the already tested opt-in MLP and LayerNorm branch head `3c88a7e534fb18e5e6ac82969ca65fb5d93ed302`.
64. Before editing, verified BuildRome's `SparseTensor` contract: coordinate-dependent spatial caches are keyed by `_scale`; `replace()` preserves cache state; `SparseChannel2Spatial` changes `_scale` by 1/2 and creates child coordinates from subdivision logits. The tile input therefore gets a fresh cache and explicitly inherits the pre-tile `_scale`; final output scale is derived from the pre-tile scale and the number of remaining upsampling stages.
65. Verified the actual BuildRome path: `joint_decode_shape()` calls `SparseUnetVaeDecoder.forward(decoder, slat_g)` directly, bypassing `FlexiDualGridVaeDecoder.forward()` mesh wrapping. The tiled method therefore returns the same seven-channel sparse output expected by the existing custom FlexiDualGrid extraction; no scene-window merge, subdivision prediction, channel semantics, or mesh extraction logic was changed.
66. Current TRELLIS.2 decoder configuration has five stages, `num_blocks=[4,16,8,4,0]`, resolution 1024 and input lattice 64. Default split `n_stages-2=3` leaves stages 0–2 global and tiles stages 3–4. For the 1024 decoder, stage 3 contains four 3×3 sparse ConvNeXt blocks and a channel-to-spatial upsampler; its nominal remaining reach is about 5.5 input-stage voxels. Margin 8 is a conservative initial hypothesis, not yet experimentally proven. Tile edge remains explicitly user-configurable.
67. Added opt-in environment controls: `BUILDROME_DECODE_TILE` (0/off by default), `BUILDROME_DECODE_TILE_MARGIN` (default 8), `BUILDROME_DECODE_TILE_SPLIT` (default 3 for five stages), and `BUILDROME_DECODE_TILE_DIAG=1` for per-tile counts. Existing full-tensor forward path is unchanged unless tile edge is positive and the module is in eval mode. Existing MLP and LayerNorm controls are retained from the base branch.
68. Implementation commits: `729e475c944ad04229de08528d38fc008255cb15` (initial port), `31965d3fabfc11c3f70257b7f64117c470988fdb` (guide propagation correction), `1dab78ae414a72257daa27aa7da8a17baeebcab6` (tile diagnostics). Latest decoder blob `4006394505d68293df715e06ef3865c38683832c`. A static source review caught and corrected two stale guide-variable references before handing over. The branch diff from base contains only `build_rome/models/sc_vaes/sparse_unet_vae.py` (141 added lines).
69. Validation status: no local execution, py_compile, CPU test, GPU test, or village inference has been performed by ChatGPT. Required next checks on the user's machine: clean working tree before switching; fetch/switch branch; py_compile; synthetic CPU full-vs-tiled coordinate/feature equivalence (partition and scale); then GPU test and full village inference with tile diagnostics. Do not claim seams or numerical equivalence are validated until a full sparse-convolution test compares the same manageable latent group through tiled and untiled decoder paths.
70. Initial proposed village run after checks: `BUILDROME_DECODE_TILE=16`, `BUILDROME_DECODE_TILE_MARGIN=8`, `BUILDROME_DECODE_TILE_SPLIT=3`, `BUILDROME_DECODE_TILE_DIAG=1`, retain `BUILDROME_MLP_CHUNK_SIZE=4096`, `BUILDROME_LAYERNORM_CHUNK_ELEMENTS=16777216`, and `--max-inflated-voxels 15000`. This is a test configuration, not a proven VRAM-safe setting; adjust tile edge downward if individual halo tiles still OOM. No downloads or local environment changes were made.


### 2026-12-24 — Synthetic GPU comparison: tiled coordinates match, features do not
71. User ran the non-zero-residual synthetic CUDA comparison against the `fix/spatial-tiled-decoder` implementation (decoder source blob at the time: `4006394505d68293df715e06ef3865c38683832c`). Sparse backend reported `flex_gemm`; attention backend reported `flash_attn`. Untiled output contained 15,743 voxels and unique coordinates.
72. With `tile=8, margin=3, split=0`, tiled output also contained 15,743 voxels, all coordinates were unique, and sorted coordinates matched the untiled output exactly. Feature comparison failed: 446 / 110,201 elements differed beyond `rtol=1e-4, atol=1e-5` (0.4%); max absolute difference 0.0005615055561065674; mean absolute difference 1.0916634209934273e-06; max relative difference 0.02151905931532383.
73. With `tile=5, margin=4, split=0`, output count and unique/identical-coordinate checks again passed. Feature comparison failed: 1,890 / 110,201 elements differed (1.7%); max absolute difference 0.0013517141342163086; mean absolute difference 4.0710478970140684e-06; max relative difference 0.13393041491508484.
74. Interpretation: the ownership/coordinate assembly is consistent for this test, but tiled feature computation is not numerically equivalent at the stated tolerance. Increasing margin from 3 to 4 while reducing tile edge from 8 to 5 did not resolve the discrepancy; because tile edge and margin changed together, this is not a controlled margin-only comparison. These results do not yet establish whether the cause is insufficient halo, tile-boundary effects, sparse-kernel numerical/order differences, or another tile-path semantic issue. Do not run the production village inference using this tiled path yet.
75. Next diagnostic: use a single-tile run (tile larger than the test volume) to check whether discrepancies exist even without inter-tile boundaries; then sweep margin while holding tile edge fixed. For each run, compare feature errors by output coordinate and distance from the corresponding tile-core boundary, as well as exact coordinate ownership. Keep the test synthetic and small until the discrepancy is understood. No repository code, local files, checkpoints, or environments were changed by this test; the test was executed by the user, not ChatGPT.


### 2026-12-24 — Controlled halo sweep: tile=8 passes exactly at margin=8 on synthetic GPU model
76. User ran the expanded CUDA diagnostic on NVIDIA RTX 5070 Ti, PyTorch 2.8.0+cu128, with FlexGEMM sparse backend. Untiled reference contained 16,432 unique output voxels (115,024 feature values). A single tile (`tile=64, margin=0`) matched the untiled output exactly: identical coordinates, zero mismatched feature elements, max and mean absolute difference 0.
77. Holding `tile=8` fixed: `margin=3` failed (368/115,024 elements, 403/16,432 voxels; max abs diff 0.000479459762); `margin=4` failed (437 elements, 443 voxels; max abs diff 0.000578224659); `margin=8` passed exactly (zero differences); `margin=12` also passed exactly. This is a controlled comparison and demonstrates that margin 3–4 is insufficient for this synthetic decoder/input, while margin 8 is sufficient for tile edge 8 in this test.
78. Smaller tiles did not behave monotonically: `tile=5, margin=4` failed (616 elements, 512 voxels; max abs diff 0.00120329857), and `tile=5, margin=8` also failed (1,858 elements, 1,142 voxels; max abs diff 0.00120389462). Thus a larger halo alone does not guarantee equivalence for every tile edge; do not assume tile=5 is safe or infer a universal halo rule from this synthetic model.
79. The coordinate sets and unique-coordinate checks passed for every tested tiled configuration. For tile=8, margin=3/4 the diagnostic's approximate boundary-distance buckets contained mismatches, while margin=8/12 had none. The current bucket calculation is only an approximate diagnostic, not a formal receptive-field proof. The single-tile exact pass indicates the tiled execution path itself can match the reference when there are no internal tile boundaries.
80. Current conclusion: synthetic validation supports `tile=8, margin=8` for this small two-stage decoder only. Production BuildRome uses a different five-stage decoder and has not been compared numerically with production weights. Keep production tiled inference disabled until an equivalent comparison is performed on a representative production decoder/group. Next: inspect the tiling partition/halo/core ownership implementation for the tile=5 anomaly; then run a production-configuration equivalence test on a safely sized latent group if memory permits. No code or local environment was changed by this diagnostic; it was run by the user.

### 2026-12-24 — Static audit of spatial tiling and third-party scene-pipeline optimization search
81. Read-only audit of `studkrevedko-prog/BuildRome-local` branch `fix/spatial-tiled-decoder`, file `build_rome/models/sc_vaes/sparse_unet_vae.py`, blob `4006394505d68293df715e06ef3865c38683832c`. Traced the stage split, tile core/halo selection, per-tile sparse tensor construction, output ownership, output scale, and optional guided-subdivision path.
82. Coordinate ownership is internally consistent for the active decoder path: `SparseChannel2Spatial(2)` maps each parent coordinate to children as (2p+s), so integer floor division by the accumulated upsampling factor maps output coordinates back to their unique ancestor at the first tiled stage. The half-open core intervals partition these ancestors without overlap; halo coordinates are context only. The output scale is divided by the same accumulated factor. No obvious deterministic coordinate-ownership or scale bug was found in the ordinary `guide_subs=None, return_subs=False` inference path.
83. Each cropped tile receives a fresh sparse tensor/cache and copies `_scale`; this is appropriate because sparse-convolution neighbor maps and spatial/channel rearrangement caches depend on the cropped coordinate set. The optional `guide_subs` branch assumes that the guided decoder enumerates exactly the same non-empty tiles in the same order; that assumption is not validated here, but BuildRome's current joint decode does not pass guided subdivisions or request returned subdivisions, so it is not the active blocker.
84. The `tile=5, margin=8` feature mismatch remains unexplained. Coordinates and unique ownership passed in the user's synthetic test, and static inspection did not reveal a definite mapping defect. A plausible alternative to insufficient halo is tile-size-dependent numerical behavior in the active FlexGEMM `masked_implicit_gemm_splitk` sparse-convolution path, since per-tile voxel counts and kernel/reduction shapes change. This is a hypothesis, not a finding. Next diagnostic should locate mismatched output voxels relative to each tile boundary and compare tile=5 at larger margins; if errors persist well inside the core, test whether changing the FlexGEMM algorithm changes the discrepancy. Do not enable production tiling yet.
85. Searched public repositories/forks and inspected relevant code/docs. The public BuildRome mirrors `PeterZs/BuildRome` and `yunho-c/BuildRome` compare identical to upstream; no third-party optimization was found in those copies. The inspected Fire3D fork `pascalorg/Fire3D` differs from upstream only in citation/model-card documentation, not inference code. Fire3D's official release supports a single-image scene protocol and textured compositional assets, but its reference validation used a 96 GB GPU; no credible 16 GB optimization fork was found in this pass.
86. Found a substantial third-party Grog3D low-VRAM patch repository: `https://github.com/kenmaro3/grog3d-4090`, patching upstream Grog3D at `0522624e62ed656937bc6124c1ad338ef4ed14f0`. Its bundled one-image textured benchmark reports 9.22 GiB PyTorch peak and 10.39 GiB whole-device peak on an RTX 4090. The patch adds sequential per-network GPU offload, chunked point conditioning, and cached point encoding. It is a patch/scripts repository rather than a maintained source fork. Its documented prerequisite is about 30 GB of free host RAM for pinned model weights; this is not a safe fit for the user's 32 GB total system RAM as-is. Its CUDA build defaults target Ada (8.9), so Blackwell sm_120 build compatibility must also be checked before considering a test. The 4090 result is not a 5070 Ti validation.
87. Also identified Mira-Scene as a functional single-image compositional scene pipeline with segmentation, depth, object meshes (SAM3D or TRELLIS.2 backend), scene assembly, and an environment map. Its inference is split across five Conda environments; no dedicated low-VRAM third-party optimization was identified in this search. WorldBuilder is indoor-only and its hardware guide says 16 GB is insufficient (24 GB minimum). LocalMesh Engine has impressive TRELLIS.2 optimizations and an 8 GB single-object target, but it reconstructs one foreground subject, not a complete environment, so it is not a functional replacement.
88. No BuildRome code, local checkout, environment, weights, or dependencies were changed during this audit. No inference or GPU test was run by ChatGPT. The user's prior synthetic GPU test results remain the only runtime evidence for the current tiled decoder.
89. Follow-up research priority: assess whether Grog3D's low-VRAM approach can be made compatible with 32 GB host RAM using file-backed weight streaming (Espalier's existing file-streaming implementation is relevant prior art), and whether its 16 GB GPU peak leaves adequate headroom on RTX 5070 Ti. In parallel, check Mira-Scene's actual VRAM requirements and texture export path. Keep BuildRome production tiling disabled pending representative equivalence testing.

### 2026-12-24 — Additional single-image scene candidates and hardware screening
90. Extended the candidate search beyond BuildRome, Fire3D, Grog3D, Mira-Scene, and WorldBuilder. 3D-Fixer is functionally relevant: it completes multiple scene instances in place from one image and includes an occlusion-aware texturing stage. Its official README requires at least 24 GB VRAM and reports validation on RTX 4090 / RTX L20; no credible low-VRAM optimization fork was found. It is therefore not a direct fit for the current 16 GB GPU without a separate optimization effort.
91. SceneRig also accepts one RGB image and outputs a Blender scene with geometry, materials, and physical settling. However, its installation guide calls for about 150 GB disk, several separate Python environments, and says its SAM 3D backend's PyTorch 2.5.1+cu121 lacks Blackwell kernels and is skipped on RTX 50-series GPUs. The research targets tabletop/robotics scenes and room scenes, not specifically outdoor street reconstruction. It is not a practical candidate for the current machine as published.
92. Fork screening did not surface a verified 16 GB optimization branch for 3D-Fixer, Mira-Scene, or SceneRig. These projects remain functional references, not recommended installs. No downloads, installations, code changes, or local tests were performed.
