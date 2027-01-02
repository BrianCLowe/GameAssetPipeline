# Long hair, built from code

Four original hairstyles. **Loose** (`groom.py`): off-centre parting, loose waves, mid-back length, falling both in front of and behind the shoulders.
**Braid** (`tied.py style=braid`): slim braids from the
temples join one heavy braid over the left shoulder. **Updo** (`tied.py style=updo`): a coiled bun with a braid round its base,
fed by slim braids from the temples. **Cascade** (`tied.py style=cascade`): a loose coil high
on the head with braids and waves falling from it. All keep a few face-framing strands.

Every strand is computed. No bought hair, scans, reference grooms, paid services or image generation. The head and tunic it
is styled on are the MakeHuman base mesh, which its authors released as CC0.

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt     # Python 3.13; bpy is Blender as a Python module
python bust.py out/bust.npz                                          # downloads the head once
python groom.py bust=out/bust.npz out=out/hair.npz                   # about 25 s; prints strand count and length
python tied.py style=braid bust=out/bust.npz loose=out/hair.npz out=out/braid.npz   # after groom.py ; or style=updo, style=cascade
python render.py --bust out/bust.npz --hair out/hair.npz --out out/ --views front,face,back --res 1300
python export_abc.py out/hair.npz out/LongHair.abc 40 1200           # points per strand, guide hairs
```

Settings go on the `groom.py` line, for example `N=40000 wave=0.6 period=14 locks=300 seed=5` (strands, wave size in cm, wave
length in cm, number of locks, variation).

- To set up two of the styles moving in Unreal, see [`unreal/`](unreal/README.md).
- In Unreal, import with rotation (90, 0, 0) and scale (1, -1, 1); the face then looks along +Y. Tint the scalp under the hair in
  the skin texture, or bright skin shows through at the crown.
- Gold jewelry (`jewelry.py`): engraved cuffs, chains with drops, and a leaf vine for the bun, sized from the hair. Make the hair with
  `tied.py ... jewels=1`, then `python jewelry.py bust=out/bust.npz hair=out/braid.npz out=out/braid_gold glb=1`, and preview with
  `render.py --hair out/braid_gold_hair.npz --jewels out/braid_gold.npz` (that hair file has stray strands tucked into the cuffs). The meshes are dense (150,000 to 380,000 triangles); use Nanite or reduce them.
- For Unreal, thin the tied styles with `N=45000` (strands get thicker to match) and export all 150 points, so the small braids stay
  crisp.
- To give each part its own physics, add `--parts` to `export_abc.py`: the bun, each braid, the loose waves and the face strands
  become separate groom groups. Make the hair with `tied.py`. With it, `--rope 1` cuts each hanging braid from its strands at the tie and gives it one
  guide down its middle (import that group with interpolation distance Index), and `--only 1` writes just the listed groups, so one
  braid can be a groom of its own that follows bones.
- `jewelry.py ... split=2` also writes each cuff of the cascade's braid 2 (3 and 4 are the back braids), and the chain on its first
  cuff, as separate pieces to hang on the braid's bones. `OUT_pieces.npz` holds where each sits, in the same space as the `.npz` meshes.
- Units are cm, Z up, the face looks along -Y, and the origin is at crown height, not at the feet.
- The Alembic file carries `groom_guide`, `groom_width`, `groom_root_uv`, `groom_id` and `groom_group_id` for Unreal's groom
  importer (enable the Alembic Groom Importer plugin).
- The styles are written for the stand-in head. For another character, line its head up first, then style and export as usual:

```
python fit.py out/bust.npz character.npz out/fitted.npz              # what character.npz holds is described in fit.py
python groom.py bust=out/fitted.npz out=out/hair.npz
python export_abc.py out/hair.npz out/LongHair.abc 40 1200 --bust out/fitted.npz
```
