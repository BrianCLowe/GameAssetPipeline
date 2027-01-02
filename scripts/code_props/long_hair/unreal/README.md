# The moving hairdos in Unreal

Sets up two of the scripted hairdos on Tina with Physics Director, plays them, films them and measures them: the **high updo with gold**
(`updo.json`) and the **long loose hair** (`loose.json`). The hair itself comes from the scripts one folder up. Tested with Unreal 5.9 on Windows.

Nothing from Tina is in this repo. All files go to a work folder outside the repo; name it in `HAIR_WORK`.

## What you must supply

| What | Where the scripts look |
|------|------------------------|
| Tina's head | `/Game/Tina/Unpacked/TinaAssembled/Face/SKM_MC_Tina_FaceMesh`, with its materials and textures |
| Tina's body, with its physics asset | `/Game/PhysicsPainterShowcase/ModularFemale/SKM_Showcase_TinaBody_NAC` and its `_PhysicsDirector` folder |
| Her tunic | `.../ModularFemale/SKM_Showcase_TinaTunic`, and its material and textures under `/Game/Outfit/Medieval_Tunic_Dress_01` |
| The walk | `.../ModularFemale/AS_MH_GardenStroll_Loop` |
| The PhysicsDirector plugin | `HAIR_WORK/uepd/Plugins/PhysicsDirector` |

Use copies in the scratch project. To set up another character, change `SH` and `FACE` and the three mesh names in `ue_film.py`, and the same paths in
`ue_export_character.py` and `ue_colliders.py`. The bone names in `keep_body` (`updo.json`) are Tina's too.

## Making it from nothing

```
set HAIR_WORK=D:\hair                      (PowerShell: $env:HAIR_WORK = "...")
set UNREAL_EDITOR=...\UE_5.9\Engine\Binaries\Win64\UnrealEditor.exe
```

1. **Project.** Copy `project/` to `HAIR_WORK/uepd`, add the assets above under `Content` and the plugin under `Plugins`, and add the
   `[CoreRedirects]` from PhysicsDirector's `DefaultEngine.ini`. Build it:
   `Build.bat UnrealEditor Win64 Development -Project=HAIR_WORK\uepd\HairPD.uproject`. `HairProbe` is a small helper that reads the simulated guides.
2. **Tina's shape.** Run `ue_export_character.py` in the project (`-ExecCmds="py <path>"`). It writes `tina/*.glb`. Then, with the Python from
   [`../README.md`](../README.md) (`requirements.txt`):
   ```
   python ../bust.py %HAIR_WORK%/out/bust.npz
   python convert_character.py
   python character_for_fit.py
   python ../fit.py %HAIR_WORK%/out/bust.npz %HAIR_WORK%/tina/character.npz %HAIR_WORK%/out/tina_bust.npz
   ```
3. **Hair, gold and bones.** `python build_hair.py`, then `python build_rigs.py 2`, `3` and `4`. About a minute in all. The result is in `out/gold4`
   and `out/Tina_loose.abc`.
4. **Film.** `python film.py updo1=updo.json loose1=loose.json`. Use a new name for each film. `--command` prints the line for a job queue instead;
   then run `film.py ... --wait-only` beside it.

There is **no map to open**. `ue_film.py` builds the level, starts Play and sets most things up while playing. The saved `L_<name>` maps are empty.

## The scripts

| Script | Does |
|--------|------|
| `ue_film.py` | Everything inside Unreal: import, settings, bone chains, strand weights, scene, movement, pictures |
| `ue_live.py`, `film.py` | Keep one Unreal open for several films, and drive it |
| `rule.py` | The rule for loose hair; writes the stiffness curves into a settings file |
| `compare.py NEW OLD` | Sudden moves, and how far guides, braids and gold differ between two films |
| `held.py NAME` | Which ties and buns Physics Director found |
| `grav.py`, `lean.py` | How far hair goes round with the head, and how it leans. The usage is at the top of each |
| `ue_colliders.py`, then `clothm.py NAME` | How much hair is inside the tunic. `ue_colliders.py` runs in Unreal once and closes it |

## The movement

13.5 s at a fixed 60 steps a second: still, head turned 47 degrees one way (held 1.85 to 3.85 s), the other way (held 5.55 to 7.55 s), walking from
8.6 s, body turned 80 degrees from 10.2 to 11.1 s, then settling.

## Settings in use

| | Updo: bun | Updo: back waves | Updo: face strands | Long loose |
|---|---|---|---|---|
| Groom group | 0 | 1 | 2 | 0 |
| Simulated guides | 347 | 329 | 96 | 1200 |
| Bend stiffness | 1000 | .0265 | .0265 | .0265 |
| Curve, end value (from 35% on) | 1 | .04449 | .00356 | .03 |
| Bend damping | .1 | .05 | .05 | .053 * |
| Collision radius, cm | off | 2.1 | .5 | 2.1 |
| Air drag | .1 | .3 | .15 | .144 * |
| Strand viscosity | 0 | 0 | 0 | .64 * |
| Static and kinetic friction | .1 | 1.0 | 1.0 | 1.0 |

\* Written by the plugin; the values for these in `loose.json` have no effect (see below).

For all: 8 sub-steps, 8 iterations, 8 points per guide, Project Bend on, gravity preloading 0, Angular Springs, local simulation on
the head bone. The plugin's own values are 6, 6, Project Bend off and .08.

**Which values count.** With one group (long loose) Physics Director turns the component's override on. Then stiffness, damping, friction, radius,
viscosity and drag come from the **component**, and the asset's are ignored. With groups of
different stiffness (updo) the override is off and the **asset** counts. The curve always comes from the asset. `fix` in the settings files writes
friction to both. It is applied after Play starts, because the plugin writes the component then, with friction left at .1 and the radius limited to about 1.6.

**Braids** (three, each its own groom with one guide, not simulated; the bones move the strands):

| | |
|---|---|
| Bones | 21 over the shoulder, 17 and 15 at the back, and one more for the chain on the first cuff |
| Mass | .05 per bone, chain .0075 |
| Joint springs (slerp, acceleration) | stiffness 3000 at the tie to 300 at the end, damping 110 to 35; chain 20 and 4 |
| Limits | swing 22, twist 8 degrees; chain 35 and 20 |
| Damping | linear .6 to 1.2, angular 4 |
| Thickness | braid radius + .35 cm over the shoulder, + 3.6 cm (slack .8) at the back, so that the back braids lie on the loose hair |
| Body collision radii | made smaller where they overlap the shoulder braid at rest. `keep_body` thickens the listed body shapes first |
| Contact | friction .6, only with a hidden copy of the body, not with each other |
| Solver | 24 position and 4 velocity iterations, 6 physics sub-steps per frame |
| First second | springs 60 times stiffer until step 60, then as above |

## Traps

- Hair strands must be poly lines. Import with rotation (90, 0, 0) and scale (1, -1, 1).
- Turn on Enable Deformation **before** making the strand weights. Set the deformer, then reload the groom.
- Keep the bone mesh visible, but out of every render pass. Hidden, the strands stop following.
- Set joint limits and springs on the live joints. Those in the physics asset don't reach Play.
- Physics Director puts its animation setup on Tina and the hidden body when Play starts. `pose()` switches it back each step.
- Film from a fresh Play. Snapping her back after the body turn throws hair and braids over the wrong shoulder, and they stay there.
- Pin the braid grooms in the world (`pin` in `updo.json`), so that only the bones move the strands. Otherwise the cuffs slide off the
  braids while she moves fast.
- A number of points other than 8 changes how stiff the same value is.
- The tunic's woven texture is missing in the films. The cause is not known.

## What was run after the scripts were cleaned up for this repo (2027-01-02)

- **Run in Unreal:** `ue_film.py` with `updo.json`, a whole film. The simulated hair, braids and gold match the film made with the script it came from, apart
  from small differences that two runs always have.
- **Run on a PC:** the four steps for hair, gold and bones. With the same head fit they give the same files as the ones filmed. Also `rule.py`, `compare.py`, `held.py`,
  `grav.py`, `lean.py` and `clothm.py`. `film.py` was run with a stand-in for Unreal.
- **Changed after that:** `film.py` now reports a film that failed, and an editor that stopped answering. That was tested with a stand-in for Unreal,
  together with `ue_live.py` and the last part of `ue_film.py`, not in Unreal itself.
- **Only checked for syntax:** `ue_colliders.py` and `ue_export_character.py`, where only the paths changed. The `project/` folder is a copy and was not built.
- **Not filmed again:** `loose.json`. Its values are the ones of the last long loose film, which had the older plugin (PhysicsDirector a9e8f30).
