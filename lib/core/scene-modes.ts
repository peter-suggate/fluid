/**
 * A scene played in several modes (a game's levels): the record its modes share, how they are authored, and the
 * catalog's check of them. Type-only imports, so a game bundle can author its modes without loading the catalog's
 * dependencies (lib/core/scene-definition.ts draws the library card; lib/core/scenes.ts runs the check).
 */
import type { SceneDescription } from "./model";
import type { SceneDefinition } from "./scene-definition";

/**
 * One scene played in several modes, such as a game's levels.
 *
 * A mode is a different document, not a delta (Canal Digger's levels differ in
 * terrain, spring and brick pools), so each mode stays a complete definition
 * with its own stable id: URLs, saved scenes, lanes, best scores and a round's
 * "next level" name the mode. What makes them one scene is this record, shared
 * by every mode: the library shows the scene as one card that opens its first
 * mode, and the scene offers its modes from inside (the game HUD's cards), so a
 * mode is never a trip back to the library. Author them with
 * {@link sceneWithModes}; the catalog checks them with {@link sceneModeErrors}.
 */
export interface SceneModes {
  /** The scene's own identity: its library card. Never a document id. */
  readonly id: string;
  readonly name: string;
  readonly blurb: string;
  /** In play order; the first is what the library card opens. */
  readonly modes: readonly SceneMode[];
}

export interface SceneMode {
  /** The mode's definition id. */
  readonly id: string;
  /** The mode's own name, without the scene's ("First furrow"). */
  readonly name: string;
}

/** A mode as authored: its name and blurb, and the document it builds. */
export interface SceneModeSource extends SceneMode {
  readonly blurb: string;
  readonly build: () => SceneDescription;
}

/**
 * The definitions of one scene's modes: everything but identity, name, blurb
 * and body is the scene's, shared by every mode.
 */
export function sceneWithModes(
  scene: Omit<SceneDefinition, "build" | "buildAt" | "preview" | "modes">,
  modes: readonly SceneModeSource[],
): SceneDefinition[] {
  const record: SceneModes = { id: scene.id, name: scene.name, blurb: scene.blurb, modes: modes.map(({ id, name }) => ({ id, name })) };
  return modes.map(({ id, name, blurb, build }) => ({ ...scene, id, name: `${scene.name} · ${name}`, blurb, build, modes: record }));
}

/**
 * What is wrong with a catalog's modes, as messages (none when they agree).
 *
 * Every mode a record lists must be a definition carrying that same record,
 * in the record's order, and every definition carrying it must be listed; a
 * scene's id may not also name a definition or another scene.
 */
export function sceneModeErrors(definitions: readonly SceneDefinition[]): string[] {
  const errors: string[] = [];
  const ids = new Set(definitions.map((definition) => definition.id));
  const scenes = new Map<string, SceneDefinition[]>();
  for (const definition of definitions) {
    if (!definition.modes) continue;
    const members = scenes.get(definition.modes.id);
    if (members) members.push(definition);
    else scenes.set(definition.modes.id, [definition]);
  }
  for (const [id, members] of scenes) {
    const record = members[0]!.modes!;
    if (ids.has(id)) errors.push(`Scene ${id} names both a definition and a scene with modes`);
    if (members.some((member) => member.modes !== record)) errors.push(`Scene ${id}: its modes do not share one record`);
    const listed = record.modes.map((mode) => mode.id).join(", "), found = members.map((member) => member.id).join(", ");
    if (listed !== found) errors.push(`Scene ${id} lists modes ${listed} but the catalog holds ${found}, in that order`);
  }
  return errors;
}
