# Status and next steps

**Written**: 2027-01-02. For anyone continuing this work. The skills say how to do things; this page says what was decided, why, and what is open.

## Read first

Before sending any picture to an image-to-3D model, read [`skills/ue-3d-asset-pipeline/SKILL.md`](../skills/ue-3d-asset-pipeline/SKILL.md). A paid car run skipped it and sent a picture with several views. The picture should have been cut into one image per view and upscaled, and the turnaround check run before paying.

## Decisions

| Decision | Why |
|----------|-----|
| **Tripo on fal.ai makes the models** | Best price and quality so far. Local generators (Pixal3D) came nowhere near it and were dropped. A dearer model is welcome if it is clearly better |
| **Every paid call needs the owner's yes** | `make_prop.py` and `run_fal_3d.py` show the cost until `--pay`, with a limit of $3 a run. One order can't be paid twice |
| **Hard-edged props can be made by script**: doors, crates, furniture, simple weapons | The [medieval door](../scripts/code_props/medieval_door/README.md) convinced the owner. Creatures and statues stay with Tripo |
| **Tatami oak is the standard for scripted wood** | Chosen side by side. Oak gives pores and fibres, the script gives growth rings, cracks, wear and rust. Hewn oak looked like plaster |
| **65,000 to 75,000 triangles for prepared props** | 100,000 moved a fold onto a chess queen's nose |

Tatami is Apache-2.0. Its text-to-image step uses FLUX.3 Klein, whose licence has a revenue limit and asks for outputs to be looked over before release. Read it before selling anything made that way.

## Lessons

- **Torn models** came from reducing a mesh whose points were split at texture seams, without welding first. `prep_prop.py` welds. A torn model can't be repaired afterwards, so go back to the full-quality source.
- **Compare the sides of a generated picture** before paying. One car's left and right sides were different cars at nose and tail.
- **Size cars by length**, not height.
- **A bluish roughness and metal sheet can be taken for a normal map** by Unreal, which drops the metal. Keep red at 1 in such sheets.
- **Turn off "Bake Meshes"** when importing models with moving parts, or the pivots move.
- **Check SM6 and Nanite before judging a model in Unreal.** In SM5 a stand-in mesh is drawn that loses thin parts.
- Judge surface relief in Unreal's light. Blender hid pits that Unreal showed.
- Draw back faces in a color before going to Unreal. They are holes there.

## What is open

- **Gate 2, in Unreal**: no checks yet for texture types, moved wheel pivots, grey placeholder materials, or whether SM6 and Nanite are really on. Needs a real Unreal run.
- **`ue_import_prop.py` takes props with one mesh only.** A script for a car with many parts is in the car folder, not yet run in its short form.
- **Gate 1 limits are thin.** The ripple limit of 0.8 degrees rests on two cars, and the limits for turnarounds rest on one pair.
- **`--resume` in `make_prop.py`** was only tested offline.
- **More lenses for 3D assets.** The owner knows they are few and asks for suggestions when a need shows up. Extend one before adding one.
- Left over on prepared chess pieces, only visible very close: a fold at the queen's eye, and flecks on the knight. On the door: faint ripples in the grain, and a crosshatch on the sawn ends of the back boards.
- Some working prop scripts (theme sounds, Tripo imports, polishing) still live only in a game project and could move here.

## Long hair by script

[`scripts/code_props/long_hair`](../scripts/code_props/long_hair/README.md) makes four styles and gold jewelry. To fix: the cuff behind the left ear is tight, a bare patch above the ear has a hard edge, and the tied-up style shows no gold from the front. Cheaper versions for distance don't exist yet. The moving setup in Unreal, with its settings and traps, is in [`unreal/`](../scripts/code_props/long_hair/unreal/README.md).

Two things that failed: letting physics drape the hair while styling (it crumpled at the shoulders), and tying the wave to strand length (it follows height now).

## Car

[`scripts/code_props/baroque_car`](../scripts/code_props/baroque_car/README.md) holds two cars: one built by script, and one rebuilt on a Tripo shape, which the owner chose. Its "Handover" section covers the method, what is left and why, Unreal import settings and traps.
