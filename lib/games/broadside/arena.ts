/**
 * The cove: 12 x 9 m of sea 1.25 m deep at h = 12.5 cm (96 x 28 x 72 cells, a 3.5 m tall domain). The domain holds
 * the galleons' rig: the courses' heads hang at about 3.05 m (yard 1.84 m above a keel resting near 1.2 m), and cloth
 * must stay inside the container lattice its solid field covers.
 */
export const ARENA = { width_m: 12, height_m: 3.5, depth_m: 9, waterline_m: 1.25, cell_m: .125 } as const;
