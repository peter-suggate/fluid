/** Stable solid-world table entries shared by voxel architecture and moving fixtures. */
export const workshopMaterials = {
  sandstone: {
    id: 25,
    name: "Red sandstone",
    color: [0.62, 0.27, 0.105],
    roughness: 0.84,
    metallic: 0,
  },
  glacier: {
    id: 26,
    name: "Blue glacier ice",
    color: [0.19, 0.6, 0.78],
    roughness: 0.19,
    metallic: 0,
  },
  kelp: {
    id: 27,
    name: "Coastal turf",
    color: [0.12, 0.22, 0.085],
    roughness: 0.92,
    metallic: 0,
  },
  saffron: {
    id: 28,
    name: "Saffron canvas",
    color: [0.96, 0.39, 0.038],
    roughness: 0.86,
    metallic: 0,
  },
  brass: {
    id: 29,
    name: "Polished brass",
    color: [0.82, 0.49, 0.16],
    roughness: 0.25,
    metallic: 0.78,
  },
  verdigris: {
    id: 30,
    name: "Patinated copper",
    color: [0.09, 0.37, 0.32],
    roughness: 0.42,
    metallic: 0.36,
  },
  teak: {
    id: 31,
    name: "Oiled teak",
    color: [0.2, 0.08, 0.035],
    roughness: 0.7,
    metallic: 0,
  },
} as const;
export type WorkshopMaterial = keyof typeof workshopMaterials;
