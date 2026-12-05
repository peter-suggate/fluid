/**
 * Authoring helpers for game scenes. A scene builder composes entity records straight from the plugins it ships with
 * (no catalog import, so bundles never import lib/interaction/installed.ts, which imports them); the host's catalog
 * validates the document when it plans it, and refuses anything unknown.
 */
import type { Connection, EntityKindPlugin, EntityRecord, InteractionDocument, JsonObject, Transform } from "../../interaction/contracts";
import type { Vec3 } from "../../core/model";
import { ROUND_BEHAVIOR, roundPorts } from "./round";

const IDENTITY = { x: 0, y: 0, z: 0, w: 1 };

/** One entity of `kind`, its behaviors from the kind's own recipe; config entries override the kind's defaults. */
export function gameEntity(kind: EntityKindPlugin, id: string, at: Vec3 | Transform, config: JsonObject = {}, name?: string): EntityRecord {
  const merged = { ...kind.schema.defaults, ...config };
  const errors = kind.schema.validate(merged);
  if (errors.length) throw new Error(`${kind.id} ${id}: ${errors.join(", ")}`);
  const transform = "position_m" in at ? at : { position_m: { ...at }, orientation: IDENTITY };
  return { id, kind: kind.id, name: name ?? kind.editor.label, transform, version: kind.schema.version, config: merged, behaviors: kind.compose(merged) };
}

/**
 * The document, with every behavior that emits the round's inputs (score, objective, outcome) connected to the one
 * round, and the round's phase connected to every behavior that takes a `phase` input. `ports` answers which ports
 * a behavior type declares (the bundle's plugins); extra connections are kept as given.
 */
export function gameDocument(entities: readonly EntityRecord[], ports: (type: string) => { inputs: readonly string[]; outputs: readonly string[] } | undefined,
  extra: readonly Connection[] = []): InteractionDocument {
  const rounds = entities.flatMap(e => e.behaviors.filter(b => b.type === ROUND_BEHAVIOR).map(b => ({ entity: e.id, behavior: b.id })));
  if (rounds.length !== 1) throw new Error(`A game scene has exactly one round, not ${rounds.length}`);
  const round = rounds[0]!, connections: Connection[] = [...extra];
  for (const entity of entities) for (const behavior of entity.behaviors) {
    if (behavior.type === ROUND_BEHAVIOR) continue;
    const declared = ports(behavior.type);
    if (!declared) throw new Error(`gameDocument: no plugin declares behavior type ${behavior.type}`);
    for (const port of [roundPorts.score.id, roundPorts.objective.id, roundPorts.outcome.id]) if (declared.outputs.includes(port))
      connections.push({ id: `${entity.id}.${behavior.id}.${port}`, source: { entity: entity.id, behavior: behavior.id, port }, target: { ...round, port } });
    if (declared.inputs.includes(roundPorts.phase.id))
      connections.push({ id: `round.phase.${entity.id}.${behavior.id}`, source: { ...round, port: roundPorts.phase.id }, target: { entity: entity.id, behavior: behavior.id, port: roundPorts.phase.id } });
  }
  return { schemaVersion: 1, entities: [...entities], connections };
}
