# Warehouse

`warehouse.py` builds a mostly empty warehouse hall for HyperDrone experiments that bring their own obstacles (gates, overlay assets, composed GLBs). With Blender 5.3.0 the output is byte-reproducible (SHA-1 `77d055df9fe567fd73201bd925647a65851b0642`):

```
blender -b --factory-startup -P src/hyperlux/originals/warehouse/warehouse.py -- warehouse.glb
```

The origin is the centre of the floor (z = 0), with +x along the 36 m length, +y along the 24 m width and +z up to the 8.5 m roof deck; Blender coordinates equal the HyperLux FLU frame. The yellow outline marks the clear floor, x ∈ [-16, 16] and y ∈ [-9.8, 9.8]. Pallet racking lines the +y wall, dock doors (x = -9, 3, 9) the -y wall, and personnel doors sit at y = 9 on the -x wall and y = -9 on the +x wall. The bay signs A1–A6 (+y), B1–B4 (+x), C1–C6 (-y) and D1–D4 (-x) break the hall's symmetry.

Every root node is one segmentation instance labelled in the `rl-tools-warehouse` taxonomy; semantic rendering alongside scenes of another taxonomy (e.g. `ai2thor-hab`) requires a remap.
