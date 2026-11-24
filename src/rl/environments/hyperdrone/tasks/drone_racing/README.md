# HyperDrone racing

A 42.3 g brushless Crazyflie flies a fixed course through four coplanar rectangular gates. Numbering the gates from left to right, the pilot flies 1 → 3 → 2 → 4 → 1, crossing the row in alternating directions. The start is level, airborne and stationary with position and heading jitter. At 25 Hz the actor reads forward-facing RGB and a noisy six-axis IMU and outputs four direct motor commands. HyperDrone takes four integration substeps per command.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DRL_TOOLS_HYPERLUX_BACKEND=OPTIX
cmake --build build --target rl_environments_hyperdrone_tasks_drone_racing_ppo_cuda -j5
racer=build/src/rl/environments/hyperdrone/tasks/drone_racing/rl_environments_hyperdrone_tasks_drone_racing_ppo_cuda
CUDA_VISIBLE_DEVICES=0 "$racer"
```

The target requires CUDA, OptiX, JSON and tar support. One GPU handles rendering, dynamics and PPO for 512 vehicles. The default training seed is 1. Run `CUDA_VISIBLE_DEVICES=1 "$racer" 2` on a second GPU for an independent training run. To evaluate a saved actor on a new set of arenas, run `"$racer" 17 /path/to/checkpoint.tar`. The executable prints its ExTrack directory.

## Policy and evaluation

PPO trains the actor from random weights. Its two 96-unit ReLU layers use horizontal and vertical color edges pooled over 3×3 cells of one 48×30 frame. The frontend measures changes in normalized RGB with a smaller contribution from brightness changes, which makes gate paint visible against tiled floors. The remaining inputs come from gyro and accelerometer samples, including integrated attitude and leaky velocity and displacement estimates relative to launch. The actor receives 320 image features and 17 inertial features. CUDA rollout, checkpoint evaluation and host sensor tests share `integrate_imu` and `sensor_feature`. The privileged critic sees vehicle pose, velocity and the next gate. Rendering, swept frame collisions and race scoring use the same gate geometry with 8 cm of vehicle clearance for collisions. The trainer owns lap statistics and exports trajectories for replay.

Four arenas contribute to each PPO batch. The 48 training arenas vary light color and position, exposure, floor color and tiling, furniture, perimeter clutter and gate paint, stripe count, thickness, roll and aperture. Half are enclosed and half have open skies. The evaluation reloads `steps/<step>/checkpoint.tar` and flies deterministic motor means from the start line. Each seed selects 16 held-out arenas with 128 jittered starts each. The first gate crossing starts the clock. A lap ends on the next crossing of that gate after all four ordered passages. A collision, missed gate, course excursion or 44 seconds ends an attempt.

`metrics.jsonl` reports one, two and eight consecutive laps per arena and across the evaluation, with the mean first-lap time among finishers. Paired runs freeze the first camera frame or blank its features while preserving the IMU. `trajectories.csv` records the first vehicle attaining the largest gate count in each arena and identifies it by instance index. The tar includes four example network inputs and corresponding motor outputs.

## Measured performance

Training seeds 1 and 2 took 512 and 500 seconds respectively on one RTX 5060 Ti per run. The second GPU ran independent experiments concurrently. Timings include initialization and 15,000 PPO updates over 245,760,000 transitions. On the same 16 validation arenas, seed 1 finished eight laps 29 times and seed 2 once in 2,048 starts each.

On 64 additional arenas (evaluation seeds 101–104), the seed 1 checkpoint completed one lap in 6,420 of 8,192 starts, two laps in 4,778, and eight laps in 128. Every arena had a one-lap finish and 42 had an eight-lap finish. Successful first laps averaged 3.38 seconds. Freezing or blanking the camera produced zero laps across the same starts.

| Seed 1 visual frontend | One lap | Two laps | Eight laps |
| --- | ---: | ---: | ---: |
| Per-channel contrast | 534 | 51 | 0 |
| Per-channel contrast above the IMU-estimated horizon | 0 | 0 | 0 |
| Normalized RGB with brightness contrast | 1,468 | 1,106 | 29 |

All three frontends trained on the same interleaved arena sequence and flew the same 2,048 validation starts. On a further matched test with furnished rooms, tiled floors and striped gates, normalized RGB finished one lap in 1,436 of 2,048 starts. Rotating and tinting the floor seams and switching to unseen gate stripe counts reduced this to 168, with 73 two-lap finishes and zero eight-lap finishes. In a separate exposure test, applying 0.5× or 1.5× additional camera gain to the same 16 mixed validation arenas changed first-lap finishes from 1,542 to 1,500 and preserved 29 eight-lap finishes.

Training with random floor-seam orientation and tint improved first-lap finishes on the diagonal-floor test to 345 of 2,048, but yielded zero eight-lap finishes on the mixed validation arenas. Removing the brightness term in that training setup reduced diagonal-floor finishes to 218. The default retains the brightness term and axis-aligned training tiles.
