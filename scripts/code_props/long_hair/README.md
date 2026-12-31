# Long loose hair, built from code

One original hairstyle: off-centre parting, loose waves, mid-back length, falling both in front of and behind the shoulders.
Every strand is computed. No bought hair, scans, reference grooms, paid services or image generation. The head and tunic it
is styled on are the MakeHuman base mesh, which its authors released as CC0.

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt     # Python 3.13; bpy is Blender as a Python module
python bust.py out/bust.npz                                          # downloads the head once
python groom.py bust=out/bust.npz out=out/hair.npz                   # about 25 s; prints strand count and length
python render.py --bust out/bust.npz --hair out/hair.npz --out out/ --views front,face,back --res 1300
python export_abc.py out/hair.npz out/LongHair.abc 40 1200           # points per strand, guide hairs
```

Settings go on the `groom.py` line, for example `N=40000 wave=0.6 period=14 locks=300 seed=5` (strands, wave size in cm, wave
length in cm, number of locks, variation).

- Units are cm, Z up, the face looks along -Y, and the origin is at crown height, not at the feet.
- The Alembic file carries `groom_guide`, `groom_width`, `groom_root_uv`, `groom_id` and `groom_group_id` for Unreal's groom
  importer (enable the Alembic Groom Importer plugin).
- The hairline and parting are written for this head. Another head needs those numbers fitted to it first.
