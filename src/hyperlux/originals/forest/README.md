# Forest

`forest.py` builds a dense spruce–birch forest for HyperDrone experiments that bring their own obstacles (gates, overlay assets, composed GLBs). With Blender 5.3.0 the output is byte-reproducible (SHA-1 `edc4844529111a92755b95b3d845d61bb1faa04c`):

```
blender -b --factory-startup -P src/hyperlux/originals/forest/forest.py -- forest.glb
```

The origin is the centre of the core at terrain datum, +z up; Blender coordinates equal the HyperLux FLU frame. The 72 m tile holds a 50 m core (|x|, |y| ≲ 25 m) of mature spruce and birch with a young-spruce mid-storey, deadwood, rocks, ferns and blueberry, around a trail from the west to the east edge and a clearing at (6, 5) crossed by a windthrown spruce. A boulder field sits near (−15, 13). Terrain undulates by about ±2 m in the core and rises 5.5 m at the rim. A belt of young spruce on the rim and a distant-forest wall 2 m outside the tile (class `backdrop`) hide the world edge.

Lighting is overcast sky light baked into albedo from ray-cast sky visibility: the ground texture, per-branch atlas bands and per-trunk tints. The scene adds a uniform ambient term and two unshadowed directional fills, so `high` and `veryhigh` render identically; added objects receive ambient and fills without baked occlusion. Free-space spawns are restricted to 4 m cells over the core, 1–8 m above the highest terrain in each cell, because a single-probe scan cannot tell under the ground from under the canopy. These cells are stored in `scenes[].extras.hssd.region_annotations`, the only region schema the GLB loader reads.

Every root node is one segmentation instance labelled in the `rl-tools-forest` taxonomy; understory and litter are grouped per 12 m cell. The scene has 1.52M triangles and loads in about 1 s with 0.7 GB host and 1.2 GB GPU memory.
