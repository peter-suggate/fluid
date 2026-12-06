# Game controls: the shared conventions

Every game reads the same way, so a player who has learnt one knows the others. These rules hold for all
games (Canal Digger, Dam Keeper, Broadside, Duck Net and any new one). `lib/games/kit/controls.ts` holds the
shared pieces. `lib/games/kit/verification/controls.test.ts` checks every game scene against these rules.

## Keys and buttons

| Input | Meaning | Who owns it |
|---|---|---|
| WASD and the arrow keys | Walk or move, relative to the screen. Up walks away from the camera. A character turns to face where it walks. | Game (`MOVE_BINDINGS`) |
| Left button | The game's main action (dig, patch, dip) | Game |
| Right button | The second action (build, throw, tip) | Game |
| Shift with the left button, or a held key | The right button's action, for a trackpad (Shift+drag builds, Shift tips, Space dips) | Game |
| Q / E | Turn the view | App |
| Wheel | Zoom | App |
| Alt+drag, middle drag, or any drag on no binding | Orbit the view | App |
| Esc | Pause (Resume, Restart and Leave on the card); Esc again resumes | App |
| Enter / Space on a card | Play, resume, or go to the next level | App |
| R on a card | Restart | App |
| 1–9 on a card | Open that level (a game with several levels) | App |

- Games never bind the app's keys. `APP_KEYS` lists them: Q, E, R, Esc and Tab.
- In a two-player game, each player's keys sit under one hand. Player 1 uses WASD and Space. Player 2 uses the arrows
  with Enter or Right Shift.
- The arrows may stand in for WASD in a one-player game without appearing in the legend.
- A result card ignores keys for its first second, so a fire key still held from the last shot cannot skip it.
- While a game runs, it receives every key. Editor shortcuts never fire mid-game.

## The game screen

While a game's HUD is up (its intro, play, pause and result), the game owns the screen:

- The editor's chrome is hidden: the scene header, the transport card, the tool and view rails, the mode chip, the
  instrument panels and the scale overlay. A simulation failure still shows.
- A card (intro, pause, result) sits over a dim backdrop that keeps clicks and the wheel off the scene behind it.
- **Edit the scene instead** on the intro card, or **Leave the game to edit the scene** on the pause card, hands the
  screen back to the editor. Running the scene again brings the game back.
- While the scene prepares, the intro card says what it is waiting on (the pane's activity: the same lines and
  progress bar as the transport card) and its button reads Loading….
- **Again** on the result card, and **Restart** on the pause card, revert the scene and play it straight away. The
  intro card does not show again. Next level opens the next scene at its own intro card.
- A game with several levels is one scene with modes (`SceneModes`, `lib/core/scene-modes.ts`): the library shows one
  card for it, opening level 1, and every card (intro, pause, result) lists the levels, the open one marked. Choosing
  another, or pressing its number, opens it at its own intro card. Each level keeps its own scene id.
- A round that is playing pauses when the window loses focus or the tab is hidden.
- A game keeps score only when something in its document feeds the HUD source's `score` port. A duel decided by its
  outcome, such as Broadside, draws no points.
- A scored game keeps its best score in this browser, per scene. The intro card shows it; the result card says
  "New best!" or the best so far.

`lib/features/interactive/game-hud.tsx` draws all of this for any game. `lib/features/interactive/verification/game-hud.test.tsx`
checks the cards, the backdrop, the loading state, the score rule, best scores and the level picker.

## The legend

The round's `controls` text is the legend. The intro card, the pause card and the strip at the bottom of the screen
all draw it.

- Items are separated by `|`.
- An item `#Name` starts a new row headed by that name, for example a player's ship.
- In keys, `A/D` means either of two keys, and `Shift+Drag` means a chord.

The legend must say exactly what the scene binds. The test fails on any of these:

- a cap that nothing binds;
- a binding the legend never mentions;
- a cap the app cannot read.

These caps are known:

- Letters
- `WASD`, `Arrows`, and the arrows `←` `→` `↑` `↓`
- `Space`, `Enter`, `Shift`, `Right Shift`
- `Mouse`, `Click`, `Drag`, `Right-click`, `Right drag`

The app appends its own keys (Q/E, Scroll, Alt+Drag, Esc) on the cards. Game legends leave them out.

## What the runtime gets

- **`ctx.camera`** (`CameraSample`: `position_m`, unit `forward`, unit `right`) is the viewer's camera, sent by the UI
  as a `view` command when it changes. `screenMove(stick, ctx.camera, speed)` turns a move stick into a world
  velocity on the ground. Send that velocity in `character-move` without `turn_rad_s`, and the motor turns the body
  to face it. A host rejects a view whose axes are not unit length or not finite.
- **`game.cursor`** (`{ state: "ready" | "blocked", label }`): a behavior that acts at the pointer publishes what a
  click would do there, or why it would not. Examples: "Click: patch", "Too far to patch: walk closer", "Bedrock:
  can't dig deeper". The UI draws it beside the cursor. A blocked cursor is amber.
- **`game.status`** (a short string): state the player needs to see, such as "Half sail" or "Reloading 2 s". The HUD
  bar draws it beside the entity's name.
- **Publishing:** publish only when a value changes, with `changePublisher()`. Call it with each tick's own `ctx`,
  because a context's `publish` belongs to its tick.

None of this names a game. The UI draws any behavior's cursor or status output.
