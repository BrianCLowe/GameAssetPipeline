# Baroque muscle car

A hero car built entirely by script from concept pictures: body, cabin, wheels, lamps, gold scrollwork and textures. No image-to-3D model is involved.

There is a second version of the same car, and it is the one the project owner picked: a Tripo model's shape, rebuilt crisp with these tools. See [A Tripo car, rebuilt](#a-tripo-car-rebuilt) and [Handover](#handover).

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

## A Tripo car, rebuilt

Tripo got the proportions and the layout of the gold closer to the pictures than the scripted body did. Up close its model was not usable: paint that rippled in reflections, melted gold, windows and lamps only painted on, and one solid piece. So its shape is measured, and everything visible is drawn again on that shape.

```
python tripo_shape/measure.py --glb baroque_car.glb --work out/tripo_shape     # about 3.5 minutes
python build.py --tripo out/tripo_shape --out out/tripo_car                    # about 2 minutes
```

The only input is the Tripo model after `scripts/prep_prop.py` (200,000 triangles, 4096 px sheets). It is not in this repo, see Handover. The measuring steps are tuned to that one model: where its lamps, grille and mirrors are, and how far off centre it sat, are numbers in the scripts. Another car needs those numbers changed.

| Step | What it does |
| :--- | :--- |
| `s1_maps` | Scales by length (4.80 m), lifts the dark paint, makes a glow map from the blue texels. |
| `s2_smooth` | Crease-keeping smoothing, and finds the wheels so they can be cut off. |
| `s3_gold` | Marks which texels are gold, so the body is measured on paint alone. |
| `s4_rays`, `s5_body` | Rays from outside on every cross-section, then a mirrored bending-energy surface through the paint. |
| `s6_end_maps`, `s7_ends` | The same for nose and tail, measured round an upright axis, because the first surface is useless where the car turns to face you. Both agree to about half a millimetre along the join on the sides. |
| `s8_sheets` | Texture sheets for the few Tripo parts that stay. |
| `hybrid.py` | Panels, windows, gold, grille, sills, scoop and spoiler on the measured body. |
| `endcaps.py` | Nose and tail with real lamp bays and round lamps, and the four gold corner plates. |

Result: about 1.33 million triangles, 83 MB, 4.8 x 2.0 x 1.35 m. Ripple in the paint fell from 1.39 to 0.16 degrees (Gate 1's limit is 0.8). Only the front lip, mirrors, tail pipes and diffuser are still Tripo's own surface.

## Handover

Written 2027-01-02 for whoever continues, person or agent.

**Decisions by the owner**
- Shown both cars side by side in Unreal, the owner picked the Tripo car to finish. We had recommended the scripted one.
- The look is dark oxblood paint, bronze scrolls, blue lights and a "Liberté" plate, from four straight-on pictures. An earlier, redder picture was dropped.
- Driving was never asked for. The car is a hero prop.
- The owner has not yet given a verdict on the finished car.

**What is left, and why**
- *A look in a normal Unreal editor window.* The car was only photographed by scripts running Unreal without a window, and viewport pictures can't be saved that way.
- *A packaged game.* Never tried. Unreal marks materials for Nanite while the editor runs, so save all materials after importing, then check a packaged build.
- *The Unreal-side checks in `ue_import_prop.py` (Gate 2)*: texture types after import, wheel pivots that moved, leftover grey placeholder materials, and whether Unreal is really in SM6 with Nanite drawing. Each caught us once on this car, and nothing automatic looks for them yet.
- *Small flaws seen in Unreal close-ups.* Only the front lip shows from normal distance.
  - Front lip: still Tripo's, so its ornament is lumpy and its gold edge has a step on each side. Draw it the way `endcaps.py` draws the rest (`lip_and_plate` in `hybrid.py` lays the scrolls on it now). Tail pipes and diffuser are Tripo's too.
  - Spoiler tips (`spoiler` in `hybrid.py`): each ends in a sharp folded point with a short dark slit at the body.
  - Side seam ahead of the tail lamps, and across the hood front: a broken hairline where the body skin meets the end skins. Either close it or widen it into a proper shut line (`cut` in `endcaps.py`).
  - Paint pattern on the last few centimetres of the spoiler is folded back, because the car is longer than the paint sheet.
- *A reduced version* for anything without Nanite, and a rig, if it should ever drive.

**Importing into Unreal (5.9)**
- `scripts/ue_import_prop.py` takes single-mesh props only, so it can't import these cars. `ue_import_parts.py` in this folder does it with the settings below and logs where each part goes. It is cut down from the longer script we used, and has not been run in this short form.
- Turn "Bake Meshes" off, or the wheel pivots move to the middle of the car.
- The nose is +X and the car's left side is -Y. Wheels spin about Y. `Calipers` must not turn.
- Use SM6 (`+D3D12TargetedShaderFormats=PCD3D_SM6` in `DefaultEngine.ini`). In SM5 Nanite doesn't run, Unreal draws its simplified stand-in mesh, and much of the thin gold disappears. Our first pictures had this fault and misled us.
- Large paint textures can stay blurry for the first minute. In one SM5 run some parts stayed placeholder grey until their materials were refreshed. It did not come back in SM6, and we never found the cause.
- Keep red at 1 in every roughness/metal sheet. Unreal took a bluish one for a normal map, and the gold lost its metal. They should come in as Masks with sRGB off.

**What went wrong, so it isn't repeated**
- The first Tripo run was made without reading `skills/ue-3d-asset-pipeline/SKILL.md`. It got only a front and a left view, so Tripo invented the tail. Give it front, left, back and right, one picture each.
- The left and right pictures showed different cars at the nose and tail. Compare the views before paying for a run.
- Scale by length, not height. The pictures disagree with each other by 4 to 5 percent.
- Patching Tripo's own nose and tail on to the new body looked fine from a distance and torn up close. Redrawing them was quicker than patching.
- Ornament projected flat smears where the body turns away. Lay it in unrolled coordinates.
- A "no faces missing" test doesn't see torn gaps between parts. Look at close-ups of every joint.

**Checked in Unreal 5.9, SM6, Nanite on everything but the glass:** no faces missing from one side in 35 views, no flicker in 7 joint close-ups, all lamps glow with the lights off, all four wheel pivots on their axles, calipers stay still. The scripted car was checked in an earlier version, before its calipers became separate.

**Gate 1 on the finished car:** WARN, no failures. The warnings are open edges where separate parts meet, 33 cm² it calls unpainted above a rear wheel (nothing shows there in a close-up), mirrored glow sheets (no lettering on them), and dark paint and tyres.

**Files not in this repo:** the finished GLBs, the Tripo model that `measure.py` needs, and the concept pictures. They are large and belong to the owner, who keeps them in a folder called `_baroque_car`.
