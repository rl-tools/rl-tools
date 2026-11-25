# Forest

`forest.py` builds a dense spruce–birch forest for HyperDrone experiments that bring their own obstacles (gates, overlay assets, composed GLBs). With Blender 5.3.0 the output is byte-reproducible (SHA-1 `f2a1e5ca1f67f2cb24031f7c8d461e2400a54e94`):

```
blender -b --factory-startup -P src/hyperlux/originals/forest/forest.py -- forest.glb
```

The origin is the centre of the core at terrain datum, +z up; Blender coordinates equal the HyperLux FLU frame. The 72 m tile holds a 50 m core (|x|, |y| ≲ 25 m) of mature spruce and birch with a young-spruce mid-storey, deadwood, rocks, surface roots, ferns, blueberry, moss and grass, around a trail from the west to the east edge and a clearing at (6, 5) crossed by a windthrown spruce. A boulder field sits near (−15, 13). Terrain undulates by about ±2 m in the core and rises 5.5 m at the rim. A belt of young spruce on the rim and a distant-forest wall 2 m outside the tile (class `backdrop`) hide the world edge.

Lighting is a sunny afternoon. The sun is five point lights 3 km away at 38° elevation from the south-west, spread over its disc so their single shadow rays soften the sunflecks. Skylight is seven unshadowed directional lights plus uniform ambient with a green bounce term, and sky visibility ray-cast at build time is baked into albedo (the ground texture, per-branch atlas bands and per-trunk tints). HyperLux traces the sun's shadows only in `veryhigh`; `high` shows it unshadowed, which renders brighter and softer. Added objects receive sun and sky light but no baked occlusion.

Free-space spawns are restricted to 4 m cells over the core, 1–8 m above the highest terrain in each cell, because a single-probe scan cannot tell under the ground from under the canopy. These cells are stored in `scenes[].extras.hssd.region_annotations`, the only region schema the GLB loader reads.

Every root node is one segmentation instance labelled in the `rl-tools-forest` taxonomy; understory and litter are grouped per 12 m cell. The scene has 2.69M triangles in a 119 MB file and loads in about 1.8 s with 1.0 GB host and 2.5 GB GPU memory.
