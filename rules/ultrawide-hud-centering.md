---
trigger: always_on
---

# Ultrawide & Super-Ultrawide UI Centering Rule (32:9 Dual-4K Safe Zone)

Brian's primary monitor is a **Samsung Odyssey Neo G9 Dual-4K (32:9, 7680×2160)**.

- **NEVER pin gameplay HUD elements, alerts, timers, score/goal readouts, piece inspectors, or interactive menus to the outer physical screen corners** (`Anchor (0,0)`, `(1,0)`, `(0,1)`, `(1,1)` at full viewport width) without constraining them to a **centered 16:9 safe-zone**!
- **Always constrain UI & HUD layouts inside a centered 16:9 safe-zone container** (e.g., max width capped to `ViewportHeight * (16 / 9)` or centered `SizeBox`/`AspectRatio`/horizontal padding, while allowing 3D gameplay and dim backdrops to render full edge-to-edge across 21:9 / 32:9).
- Every critical readout (Score, Objectives, Stampede/Singularity/Race timers, Piece Inspector, Music Bar, Campaign World Map, Pause/Win overlays) must stay comfortably inside the player's **central sightline** around the chessboard on both standard 16:9 displays and 32:9 super-ultrawide monitors.
