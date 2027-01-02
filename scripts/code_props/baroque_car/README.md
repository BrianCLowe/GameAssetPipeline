# Baroque muscle car

A hero car built entirely by script from one concept picture (front, side, top and rear views): body, cabin, wheels, lamps, gold scrollwork and textures. No image-to-3D model is involved.

```
pip install -r requirements.txt
python build.py --out out/car                      # about 100 s, writes out/car/SM_BaroqueCar.glb
python render.py --glb out/car/SM_BaroqueCar.glb --out out/car --views hero,side,front,top,rear
```

| File | What it holds |
| :--- | :--- |
| `shape.py` | The feature lines of the body (roof, belt, crease, sill), read off the picture's side, top and front views. Change these to get another car. |
| `mesh.py` | Cuts panels out of the smooth surface. Normals come from the surface, so reflections stay clean whatever the triangles do. |
| `ornament.py` | Scrolls, acanthus leaves, palmettes and crests as formulas. Drawn flat, then laid on the body. |
| `parts.py` | Panels, glass, lamps, grille, scoop, spoiler, wheels and cabin, and where each ornament goes. |
| `surfaces.py` | Every texture, including the veined paint and the lit circuits. |

Good to know:
- About 1.2 million triangles, most of them in the gold (`Ornament`). Meant for Nanite; anything else needs a reduced version.
- The nose points to +X and the wheels are separate objects with their pivots at the hubs. The brake calipers are their own object (`Calipers`), so they stay still. In Unreal, turn off "Bake Meshes" on import, or the pivots move to the middle of the car. Nothing is rigged to drive.
- Ornament is placed with the unrolled views (`gside`, `gtop`). A plain flat projection smears it where the body turns away.
- Left and right share the side paint, so lettering must not go in the paint sheet.
