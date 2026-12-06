/**
 * Duck Net's sampled-volume models (the ducks, the net pole, the basket) for Node tests: each registered from its published bake,
 * as the app's loader would (lib/core/sampled-body-loader.ts), once per realm. The bodies' recipes need them.
 */
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { decodeMeshVolume } from '../../../core/imported-assets/mesh-volume';
import { registerSampledBodyGeometry, sampledBodyGeometryReady, SampledBodyGeometry, type SampledBodySpec } from '../../../core/sampled-body';
import { RACE_BASKET, RUBBER_DUCK, STONE_DUCK } from '../duck';
import { NET_POLE } from '../net';

export const DUCK_NET_MODELS: readonly SampledBodySpec[] = [RUBBER_DUCK, STONE_DUCK, NET_POLE, RACE_BASKET];

export function loadDuckNetModels(): void {
  for (const spec of DUCK_NET_MODELS) {
    if (sampledBodyGeometryReady(spec)) continue;
    const bake = readFileSync(new URL(`../../../../public/assets/duck-net/${spec.asset}.fvx.gz`, import.meta.url));
    registerSampledBodyGeometry(new SampledBodyGeometry(spec, decodeMeshVolume(gunzipSync(bake), false)));
  }
}
