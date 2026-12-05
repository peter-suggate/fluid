import type { RigidBodyDescription } from "./model";
import { paddleboatSkin } from "./paddleboat-render";
import { seaweedSkin } from "./seaweed-render";
import { rubberDuckSkin } from "./rubber-duck-render";

/** Appearance bounds do not change the collision shape or displaced volume. */
export function rigidAppearanceSkin(body: RigidBodyDescription) {
  return seaweedSkin(body) ?? paddleboatSkin(body) ?? rubberDuckSkin(body);
}
