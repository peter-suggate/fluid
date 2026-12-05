import { createInteractionCatalog } from './catalog';
import { character, characterMotor, characterRuntime } from './features/character/definition';
import { robot } from './features/robot/definition';
import { rigidProp, rigidBody, rigidRuntime } from './features/rigid-prop/definition';
import { sceneSwitch, switchToggle, switchRuntime, staticBody, staticBodyRuntime } from './features/switch/definition';
import { movingPlatform, platformMotion, platformRuntime } from './features/moving-platform/definition';
import { triggerVolume, triggerSensor, triggerRuntime } from './features/trigger-volume/definition';
import { sealedVessel, compoundVessel, vesselRuntime } from './features/sealed-vessel/definition';
import { gameBehaviors, gameEntityKinds, gameRuntimes } from '../games/registry';
import type { PhysicsBehaviorFactory } from './runtime/physics';
/** Core features, then every installed game bundle (lib/games/registry.ts). */
export const interactionCatalog = createInteractionCatalog({ entities: [character, robot, rigidProp, sealedVessel, sceneSwitch, movingPlatform, triggerVolume, ...gameEntityKinds], behaviors: [characterMotor, rigidBody, compoundVessel, staticBody, switchToggle, platformMotion, triggerSensor, ...gameBehaviors] });
export const interactionRuntimes: readonly PhysicsBehaviorFactory[] = [characterRuntime, rigidRuntime, vesselRuntime, staticBodyRuntime, switchRuntime, platformRuntime, triggerRuntime, ...gameRuntimes];
