---
name: artcraft-data-optics
description: >-
  Deterministic numerical metrology ("Data Optics") and diagnostic contact sheets
  for 2D I2I edits, multiview turnarounds, and ArtCraft MCP / CLI workflows:
  MaterialCraft procedural PBR tile-wrap seams, PBR albedo/metal energy bounds,
  and macro-tiling blotchiness; TextureCraft 3D active-UV island coverage, mip-bleed
  gutter gaps, unfolded Darboux UV-seam tangent-normal jumps (+Y OpenGL vs -Y DirectX),
  and smart-material mask hits; VectorCraft multi-scale 64/32/24px HUD/minimap
  silhouette crispness, counter-hole collapse, and WCAG contrast; Game UI/Menu/HUD
  `32:9` safe-zones, snow/dungeon translucency legibility, `9-slice` stretch smearing,
  and button hover-focus/jitter (`ui`); plus 2D Before<->After I2I edit-drift
  (`edit_drift`) and pre-3D multiview turnaround alignment (`turnaround`).
  Activate whenever authoring, editing, or auditing 2D concepts, turnarounds, materials,
  3D texture sets, UI/map icons, HUD layouts, menus, or 9-slice frames.
---

# Data Optics — 2D Edit-Drift, Turnaround & ArtCraft Lenses (`scripts/data_optics.py` / `scripts/artcraft_qa_inspect.py`)

Gives AI agents deterministic numerical "magnifying lenses" over cooked **MaterialCraft**, **TextureCraft**, and **VectorCraft** outputs — as well as **2D `I2I` diffusion / `PhotoCraft` edits** (`edit_drift`) and **multiview character/prop turnarounds** (`turnaround`) — so non-visual data maps, 3D UV seam discontinuities, `24 px` HUD collapses, telephone-game pose drift, and flipped asymmetric turnaround views are caught mathematically before spending cloud 3D credits or importing into Unreal Engine 5.9.

*(All lenses can be invoked either via the unified **`python scripts\data_optics.py <lens> ...`** CLI or `python scripts\artcraft_qa_inspect.py --mode <lens> ...`.)*

## 1. The 5-Second Litmus Test (When to Use Data Optics vs. Plain Eyes)

- **Always run Data Optics (`scripts/artcraft_qa_inspect.py`) when:**
  1. **Pixels encode non-visual floating-point math** (tangent-space normals, linear roughness, metallic, height/displacement, channel-packed ORM, or generator masks).
  2. **2D maps wrap periodically or project across 3D UV seams** ($3 \times 3$ tile-wrap cliffs, $< 4\text{ px}$ UV island mip-bleed gutters, OpenGL `+Y` vs. DirectX `-Y` handedness flips across rotated UV islands, or masks missing active UVs).
  3. **Vector art will render at HUD / minimap scale** (`64 px`, `32 px`, `24 px` map pins, badges, and status icons over both dark HUD chrome and bright parchment/snow).
- **Skip heavy math when:**
  - Inspecting 1:1 flat visual key art or layered illustrations in **PhotoCraft** — `render_preview` + Two-Pass visual validation is sufficient (except checking Steam Small Capsule `231×87` title contrast).

---

## 2. Lens 1 — `MaterialCraft` Procedural PBR Optics (`--mode material`)

### Why `session_inspect` Alone Is Blind
`MaterialCraft`'s `session_inspect` only reports per-node `mean` values (`"mean": [0.5, 0.5, 0.5, 1.0]`). A completely flat `Uniform color` node (`std_dev = 0.0`) and a richly detailed weathered limestone graph report the exact same `0.50` mean, and single-tile 2D previews hide 1-pixel wrap boundary discontinuities.

### MCP Export + Data Optics Workflow
1. Call `agent_folders` to confirm MaterialCraft's `write_folder` (e.g., `<your_write_folder>`).
2. Call `outputs_export` with **`pattern: "$(graph)_$(usage)"`** (`dir` is relative to `write_folder` and auto-creates missing folders). Using `$(usage)` guarantees deterministic `_baseColor`, `_normal`, `_roughness`, `_metallic`, `_height`, and `_ambientOcclusion` filenames regardless of node labels.
3. Run the MaterialCraft optics lens:
   ```powershell
   python scripts\artcraft_qa_inspect.py --mode material --dir "<exported_maps_dir>" --out-dir "output\optics_mat_<slug>" --strict
   ```
4. **Metrics Verified (`artcraft_optics_report.json`):**
   - **Periodic Tile-Wrap Seam Ratio (`tile_wrap_seam_ratio`):** Compares `|col[0] - col[W-1]|` + `|row[0] - row[H-1]|` against adjacent interior pixel gradients (`<= 2.0` clean, `> 2.0` `WARN: VISIBLE_TILE_SEAM_RISK_*`, `> 2.8` `FAIL: BROKEN_SEAMLESS_TILE_WRAP_*`). *(Authoring Gotcha: whenever feeding custom seed bitmaps into `directional_warp` / procedural nodes, enforce strictly integer spatial-frequency harmonics `(k_x * u + k_y * v)` across `[0, 1)` — fractional harmonics like `2.25` look fine in `session_inspect` means but produce `> 4x` wrap cliffs caught here.)*
   - **PBR Albedo & Metal Energy Bounds (Linear):** Dielectrics (`metallic < 0.15`) checked against `[0.018, 0.82]` linear luminance (`> 30% < 0.018` warns `COAL_BLACK_DIELECTRIC_BASECOLOR`; `> 20% > 0.82` warns `SNOW_WHITE_LUMEN_BLOWOUT_BASECOLOR`) so Lumen GI never blows out or crushes shadows; raw metals (`metallic > 0.85`) checked for mean linear `baseColor >= 0.40` (`DARK_RAW_METAL_BASECOLOR`) so metals don't render like black charcoal in UE 5.9; `> 20%` texels in `0.15..0.85` warn `SEMIMETAL_GREY_ZONE`.
   - **Dead / Clipped Channels & Macro Blotching:** Flags `std_dev < 0.020` flat roughness (`FLAT_UNIFORM_ROUGHNESS`), crushed/pegged height maps (`std_dev < 0.012` / `> 28%` clipped), blank flat normal maps, and high `8 × 8` macro-block variance ratio `> 0.58` (`MACRO_TILING_BLOTCH_*`).
5. **Visual Exit Check:** Open `qa_material_optics_strip.png` (**Panel 1 = Half-Tile Offset Seam Crosshair**, **Panel 2 = `3 × 3` Floor Repeat**, **Panel 3 = Roughness**, **Panel 4 = Normal/Height**) and run Two-Pass visual validation.

### Comfy Tatami → Data Optics → `MaterialCraft` `bitmap_import` Pipeline (`scripts/run_tatami_pbr.py`)
For rich organic surfaces (woven wool, brocade, leather, weathered ashlar stone, mossy bark), generate a seamless 1K/2K base material set locally on RTX 4090 via **Comfy Tatami** (5-LoRA 1-step `qwen_image_edit_2509_int8_convrot` + Marigold V2 VAEs + native `SeamlessTiling`/`SeamlessTilingVAE`) and feed it into MaterialCraft for parametric weathering, colorways, roughness tuning, and metallic masks:
```powershell
# Text-to-Material (FLUX.3 Klein SeamlessTiling -> /free VRAM -> Tatami 5-LoRA PBR -> Data Optics):
python scripts\run_tatami_pbr.py --slug medieval_wool --size 1024 --auto-start-comfy --pack-orm --prompt "Seamless tileable texture, flat top-down orthographic view of ..."
# Image-to-Material (from any concept swatch / photo crop):
python scripts\run_tatami_pbr.py --slug castle_stone --image swatch.png --auto-start-comfy --normal-convention directx
```
- **Verified Conventions & Gotchas:**
  - **Normal Map Handedness:** Comfy Tatami outputs native **OpenGL (`+Y` up)** normals (`corr_y_gl ≈ +0.83` vs. 16-bit height gradients). Keep `--normal-convention native` for Blender / glTF / MaterialCraft (`normalFormat: 0`, `normalYFlip: true`), or pass `--normal-convention directx` (or `FlipGreenChannel = True`) for direct UE 5.9 import.
  - **No Metallic Map:** Tatami outputs 5 maps (`baseColor`, `normal`, `roughness`, `height` 16-bit, `ambientOcclusion`) and omits `metallic`. Import all 5 into MaterialCraft via `bitmap_import` (paths in `materialcraft_handoff.json`), wire `bitmap` nodes into a `pbr` graph (`colour_space: 0` sRGB for `baseColor`, `colour_space: 1` Linear for data maps), add `hsl` (colorways) + `levels` on roughness (opens tight matte fabric spread like wool `std=0.013 -> 0.025+`), author `metallic` (`uniform 0.0` or mask), export via `outputs_export(pattern="$(graph)_$(usage)")`, and re-run `data_optics.py material --strict`.
  - **24 GB RTX 4090 VRAM Guard:** `run_tatami_pbr.py` calls `POST /free` between Stage A (FLUX.3 Klein) and Stage B (Tatami ~21 GB) automatically — never run Tatami concurrently with a warm `learned_optics` server.

---

## 3. Lens 2 — `TextureCraft` 3D UV-Island, Seam-Normal & Mask Optics (`--mode texture`)

### Pair Built-In `TextureCraft` MCP Telemetry First (`command_run`)
Before or alongside `textures_export`, query TextureCraft's built-in engine diagnostics via `command_run`:
- `bake.log` — inspect ray-miss / cage errors immediately after `bake`.
- `textureSet.inspect` & `effect.histogram` — verify active channels and layer value spread in-session.
- `mask.export` — export any smart-material, curvature-wear, or dirt generator mask so `--mode texture --mask <mask.png>` can measure its exact hit rate on active 3D UV islands (`0%` = dead generator threshold; `> 88%` = flooded mask).

### MCP Baking, Custom PBR Layering & Export Workflow
1. **High-to-Low GPU Baking:** Import low-poly via `mesh_import`, register sculpted high-poly via `bake_mesh_add`, and run `bake` with `patch: {"high_poly": {"match_mode": "ByMeshName"}, "antialiasing": 2}` (runs on RTX 4090 GPU).
2. **Importing Custom `MaterialCraft` Maps (`resource_import` Guard):** `file.importPbrFolder` with host paths is disabled in TextureCraft MCP automation. Instead, call `resource_import` (`kind: "texture"`, path relative to `read_folder`) for each map, create a fill layer via `command_run` (`layer.add.fill`), set `layer.fill.projection` (`"triplanar"`), and bind channels via `layer.fill.set`.
3. Export cooked texture-set maps via `textures_export` (path relative to `write_folder`).
4. Run the TextureCraft 3D UV optics lens against the target `.glb` / `.fbx` / `.obj` mesh (auto-matches multi-material Texture Sets named `<mesh>_<MaterialName>_<Channel>.png`, or pass `--material <SlotName>` explicitly):
   ```powershell
   python scripts\artcraft_qa_inspect.py --mode texture --dir "<textures_export_dir>" --mesh "<model.glb>" --mask "<optional_mask.png>" --out-dir "output\optics_tex_<slug>" --strict
   ```
3. **Metrics Verified (`artcraft_optics_report.json`):**
   - **Active-UV Island Rasterization & Gutter Mip-Bleed Distance:** Extracts 3D loop triangles + UVs via headless Blender 5.3, computes PBR distributions *strictly* on active 3D surface texels (ignoring padded background gutters), and measures minimum Voronoi inter-island gap in pixels (`< 4.0 px` warns of mipmap bleed at lower UE5 mips).
   - **Unfolded Geodesic Darboux UV-Seam Normal Solver:** Matches 3D-welded edges split across UV islands, unfolds both triangles' tangent bases `(T, B, N)` along the shared 3D edge hinge (so low-poly smooth cylinder faceting adds `0.0°` baseline noise), auto-detects **`DirectX (-Y)`** vs. **`OpenGL (+Y)`** (`bFlipGreenChannel=True` on UE 5.9 import), and flags real tangent-normal seam discontinuities (`p90 > 22°` `FAIL: UV_SEAM_WORLD_NORMAL_DISCONTINUITY`).
   - **Layer Mask Active-UV Hit Rate:** Flags `DEAD_EMPTY_LAYER_MASK (< 0.25%)` or `FLOODED_LAYER_MASK (> 88%)`.
4. **Visual Exit Check:** Open `qa_texture_optics_strip.png` (dims dead UV gutters to `22%`, highlights active-UV mask hits in gold, and draws red/amber markers directly over broken UV-seam normal edges) and run Two-Pass visual validation.

---

## 4. Lens 3 — `VectorCraft` Multi-Scale HUD & Map-Pin Optics (`--mode vector`)

### Critical `VectorCraft` MCP Export Rules
1. **Square Artboard Setup:** Default documents are `612×792` pt. Create square icon artboards via `command_run` with **`id: "file.new"`** and `params: {"width": 256, "height": 256}` (note: the command ID is `file.new`, not `document.new`).
2. **Use `export` (Transparent RGBA), NOT `render_preview`:**
   - `render_preview` composites an opaque white artboard sheet (`alpha = 1.0` everywhere), which defeats alpha silhouette, counter-hole, and dark-HUD contrast checks.
   - Always call `export` with `format: "png"`, `options: {"background": "transparent", "width": 512}`, and an **absolute `path` whose parent folder already exists on disk** (`VectorCraft` `export` returns `os error 3` if the parent directory has not been created yet).

### Data Optics Workflow
```powershell
python scripts\artcraft_qa_inspect.py --mode vector --input "<exported_icon.png>" --out-dir "output\optics_vec_<slug>" --strict
```
- **Metrics Verified (`artcraft_optics_report.json`):**
  - **Artboard Clipping & Visual Center of Mass:** Flags strokes touching `<= 1 px` of any artboard border (`CLIPPED_AT_ARTBOARD_EDGE`) and alpha-weighted centroid drift `> 11.0%` (`OFF_CENTER_VISUAL_WEIGHT`, e.g. asymmetric badge geometry needing optical centering).
  - **Dual-Backdrop WCAG Contrast:** Tests composite luminance contrast against both dark HUD chrome (`L = 0.018`) and bright parchment / Horizon map paper (`L = 0.78`) (`< 2.6:1` on **both** backdrops `FAIL: LOW_WCAG_CONTRAST_BOTH_BACKDROPS`, `< 2.8:1` on either backdrop `WARN` — add a contrasting outer stroke/halo so map pins read on every terrain).
  - **Box-Filtered `64px / 32px / 24px` HUD Downsample & Counter-Hole Survival:** Measures crisp core pixels (`alpha >= 0.62`) vs. mushy semi-transparent fuzz (`0.10 < alpha < 0.50`) and tracks enclosed transparent holes (`HOLES: N -> M@24PX`) so hairline vector details that turn to grey mush or close up at `24 px` minimap scale are caught immediately.
- **Visual Exit Check:** Open `qa_vector_optics_strip.png` (`1:1` + zoomed pixel-grid previews at `64/32/24 px` on both Dark HUD and Light Parchment) and run Two-Pass visual validation (`rules/visual-sanity-validation.md`).

---

## 5. Lens 4 — 2D `Before <-> After` I2I Edit-Drift Optics (`edit_drift`)

Whenever running `I2I` edits (`FLUX.3 Klein`, Nano Banana, `PhotoCraft` layers) for `Living -> Wounded / Undead` variants, outfit/palette swaps, or iterative tweaks, **always compare `Edit_N` back against `Anchor_0`** so chained edits never play telephone:

```powershell
python scripts\data_optics.py edit_drift --before "<anchor_0.png>" --after "<edit_n.png>" --max-mutated-pct 35 --out-dir "output\optics_drift_<slug>" --strict
```

- **Metrics Verified (`artcraft_optics_report.json` + `qa_edit_drift_strip.png`):**
  - **Pixel-Locked vs. Normalized Silhouette `IoU` & 10-Band `Z`-Calipers:** Distinguishes pose/camera shift (`pixel_locked_silhouette_iou < 0.80` `FAIL`) from body-proportion warping across height bands (`Z = 10%..93%`).
  - **Backdrop Cyclorama Shift (`background_delta_e`):** Flags unmasked `I2I` passes that tint or darken the neutral studio backdrop (`dE > 10.0` `FAIL`).
  - **Collateral Foreground Mutation (`foreground_mutated_pct` vs `--max-mutated-pct`) & Structural Edge Correlation (`structural_edge_correlation`):** Measures `%` of foreground pixels with `CIE L*a*b* Delta-E > 6.0` plus Sobel structural crease retention (`>= 0.75` proves folds/anatomy stayed locked during an intentional color swap; `< 0.52` warns that anatomy reshaped). When collateral mutation exceeds `--max-mutated-pct`, composite/mask only the target region over `Anchor_0` or lower denoising strength.

---

## 6. Lens 5 — Pre-3D Multiview Turnaround Alignment & Asymmetry Optics (`turnaround`)

Run immediately after Stage 3 turnaround slicing (`01_front.png`, `02_left.png`, `03_back.png`) **before** spending credits on `Tripo H3.1 MV` or `Hunyuan 3D v3.6 MV`:

```powershell
python scripts\data_optics.py turnaround --front 01_front.png --side 02_left.png --back 03_back.png --out-dir "output\optics_turn_<slug>" --strict
```

- **Metrics Verified (`artcraft_optics_report.json` + `qa_turnaround_optics_strip.png`):**
  - **Crown & Foot-Sole Baseline Spread (`height_span_spread_pct`, `sole_baseline_spread_pct`):** Flags misaligned view scales/baselines (`> 4.5–6.0%` `FAIL`) that cause smeared double-chins and ankles in multiview-to-3D.
  - **`Front` vs. Horizontally-Mirrored `Back` Silhouette `IoU` (`front_vs_mirrored_back_iou`):** Because an orthographic `180° Back` silhouette is the horizontal mirror reflection of `0° Front`, `IoU < 0.72` (`FAIL`) or Red/Cyan blobs on Panel 4 catch the classic AI turnaround bug where asymmetric hats, scabbards, or hip pouches were drawn on the wrong side of the back view.
  - **Vertical `Z`-Elevation Landmark & Chroma Lock:** Cross-correlates `100`-bin vertical `CIE L*a*b*` profiles across views to catch belts, collars, or coat hems shifting vertically (`>= 6% Z` warn) across angles.

---

## 7. Lens 6 — Game UI, HUD, Menu, `9-Slice` & Button-State Optics (`ui`)

Defeats VLM downscale blur on `4K` / `32:9` (`7680×2160`) UI captures and stress-tests translucent menus, `9-slice` frames, and interactive button states:

```powershell
# Full-screen HUD or translucent menu overlay (32:9 safe-zone + snow/dungeon/clutter WCAG + 1:1 text crops):
python scripts\data_optics.py ui --input "<hud_or_menu.png>" --out-dir "output\optics_ui_<slug>" --strict

# 9-slice panel frame stretch audit (pixels or 0..0.49 normalized margins L,T,R,B):
python scripts\data_optics.py ui --input "<frame.png>" --nine-slice 48,48,48,48 --out-dir "output\optics_9slice" --strict

# Interactive button Normal <-> Hovered/Focused contrast & pixel-jitter audit:
python scripts\data_optics.py ui --input "<btn_normal.png>" --hover "<btn_hover.png>" --out-dir "output\optics_btn" --strict
```

- **Metrics Verified (`artcraft_optics_report.json` + `qa_ui_optics_strip.png`):**
  - **Ultrawide Centered `16:9` Safe-Zone (`ultrawide_wing_ink_pct`):** On `21:9` / `32:9` full-screen HUD captures, flags interactive widgets pinned into the outer left/right wings (`ULTRAWIDE_16X9_SAFE_ZONE_VIOLATION`).
  - **`1:1` Native-Resolution Detail Crops:** Automatically extracts up to `4` highest-density text/control clusters at `1:1` native pixels onto Panel 2 so `12–14 pt` glyphs stay razor-sharp for Two-Pass visual inspection.
  - **3-Plate Worst-Case Gameplay Backdrop Legibility (`local_wcag_p25_*`):** Composites RGBA UI layers onto *Dark Dungeon*, *Bright Snow/Sky*, and *Noisy Foliage* plates and evaluates local `9×9` glyph-to-surround WCAG contrast (crediting `2 px` outlines, drop shadows, and dark scrims while flagging bare white text that vanishes over snow).
  - **`9-Slice` Stretch-Band Smear (`--nine-slice`) & Hover Jitter (`--hover`):** Flags rivets/scrollwork entering stretchable border bands (`NINE_SLICE_HORIZ_STRETCH_SMEAR` + renders a `2.5×` UMG stretch simulation), weak gamepad/hover focus (`p95 Delta-E < 7.5`), and `>= 1 px` label jitter between `Normal` and `Hovered`.
