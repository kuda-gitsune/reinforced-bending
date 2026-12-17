# 12 — Pygame Visualization, Headless GIFs & Human Play

Implemented in `src/reinforced_bending/render/renderer.py`, `recorder.py`, and `human_play.py`.

## 1. World-to-Screen Projection (`ArenaRenderer`)

Simulation physics run in metric arena coordinates $(x, y) \in [-10, 10]^2$ with $+y$ pointing **up** (standard math orientation), whereas Pygame screen coordinates $(s_x, s_y)$ have $+y$ pointing **down**. `ArenaRenderer` transforms cleanly via:

$$s_x = c_x + x \cdot \text{scale}, \qquad s_y = c_y - y \cdot \text{scale}$$

And `screen_to_world` inverts this mapping so human mouse aiming in `play_human_vs_ai` targets exact metric coordinates.

## 2. Visual Elements & Event Particles

- **Safe-Zone Ring**: Drawn in crisp cyan during normal play ($t \le 18\text{ s}$) and pulsing crimson during **Sudden Death** ($t > 18\text{ s}$).
- **Elemental Entities**:
  - `EarthWall`: Thick stone bars whose hue shifts as HP drops.
  - `HazardZone`: Alpha-blended glowing `fire_trail` embers and rotating 3-arm `tornado` vortices.
  - `Water Vortex`: Translucent `SRCALPHA` energy bubble around the defender.
  - `Ango`: Four orbiting mini-orbs (Water, Earth, Fire, Air) with the currently active element enlarged, plus a pulsing golden **Avatar State** ring below $35\%$ HP.
- **Event Particles**: Every `CombatEvent` (`hit`, `clash`, `wall_block`, `shield_block`, `deflect`, `slam`, `nova`, `ringout`, `ko`, `avatar_state`) spawns radial fading particles.

## 3. Headless GIF Recording (`recorder.py`)

Passing `headless=True` constructs an offscreen `pygame.Surface((width, height))` without opening an OS window, converts pixels via `pygame.image.tobytes(surf, "RGB")`, and exports optimized animated GIFs with Pillow (`record_match_gif` and `record_milestone_comparison_gif`).

## 4. Human-vs-AI Controls (`human_play.py`)

| Input | Action |
|---|---|
| `W / A / S / D` | Move Up / Left / Down / Right |
| `Mouse Cursor` | Aim facing & projectiles |
| `Left Click` (or `1`) | Cast Slot 1 (Primary Attack) |
| `Space` (or `2`) | Cast Slot 2 (Mobility / Defense) |
| `Right Click` (or `3`) | Cast Slot 3 (Special) |
| `Q` | Cast Slot 4 (Avatar Element Switch — Ango only) |
| `R` / `Esc` | Restart match / Quit |
