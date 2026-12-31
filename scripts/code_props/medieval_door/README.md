# Medieval door, built from code

A plank door with forged strap hinges, nails, a ring handle and a keyhole plate. The shape and the wood and iron
textures are both computed by these scripts: no paid services, bought assets or image generation.

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt    # Python 3.13; bpy is Blender as a Python module
python build.py --out out/door                                       # GLB, PNG textures, .blend
python check.py out/door
python render.py --out out/door --views front,handle
```

For more realistic wood close up, give it a seamless oak from `scripts/run_tatami_pbr.py` (one continuous board, grain
vertical). The script keeps its own growth rings, cracks, wear and rust and takes the pores and fibres from the tile:

```
python build.py --out out/door_tatami --wood-tile <folder with *_baseColor, *_height, *_roughness> --tile-width .42 --tile-tint .9
```

Give several folders to vary the boards. Straight, clean grain works best; tool marks across the grain look like plaster.

- `geometry.py`: dimensions (`P`) and every part. Change them with `--set`, for example `--set width=1.4 --set arch_rise=0`.
- `surfaces.py`: wood and iron. Colour, roughness and height are computed per texel from the 3D position, and the normal map comes from the height in real metres.
- `build.py`: UV packing, occlusion and edge masks, textures, export.

About 22,200 triangles, one material, 4K. Real-world scale, front faces -Y in Blender, origin on the centre of the hinge pin at floor level
(front faces +Y in Unreal).

Unreal's import turns Nanite on and makes a backup mesh of about 2,100 triangles, which looks faceted wherever Nanite
isn't running. Turn Nanite off for this door, or raise its fallback quality.

Good for hard-edged props. Use Tripo for sculpted things such as creatures and statues.
