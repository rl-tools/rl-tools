"""Closed-loop deterministic evaluation and tiled MP4 rendering for target-frame PPO checkpoints."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

from einops import rearrange, repeat
import hyperlux
import imageio
import numpy as np
import torch

from hyperdrone import Config, HyperDrone
from .model import ActorCritic


SPEC_HEADER = Path(__file__).resolve().parent / "spec.h"
CAM_WIDTH = 64
CAM_HEIGHT = 40
STACK_N = 2
ACTOR_HIDDEN = 256
CRITIC_HIDDEN = 256
INIT_LOG_STD = -1.35
EPISODE_STEP_LIMIT = 120
CONTROL_DT = 0.05
CAMERA_FOV = 79.6
ACTION_EMA = 0.70


def parse_scenes(split: str, count: int) -> list[str]:
    references = hyperlux.datasets.procthor.Train200().references
    if count < 1 or count > len(references):
        raise ValueError(f"Requested {count} scenes from Train200 ({len(references)} available)")
    return list(references[-count:] if split == "val" else references[:count])


def save_checkpoint(path: str | Path, model: ActorCritic, *, model_spec: dict, env_spec: dict, provenance: dict, update: int, steps: int) -> None:
    payload = {
        "model": model.state_dict(),
        "model_spec": model_spec,
        "env_spec": env_spec,
        "provenance": {**provenance, "update": int(update), "steps": int(steps)},
        "update": int(update),
        "steps": int(steps),
    }
    torch.save(payload, Path(path))


def _materialize_spec_header(env_spec: dict) -> str:
    source = env_spec["spec_header_source"]
    if SPEC_HEADER.is_file() and SPEC_HEADER.read_text(encoding="utf-8") == source:
        return str(SPEC_HEADER)
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    cached_header = Path(tempfile.gettempdir()) / f"hyperdrone_target_frame_spec_{digest}.h"
    if not cached_header.is_file() or cached_header.read_text(encoding="utf-8") != source:
        cached_header.write_text(source, encoding="utf-8")
    return str(cached_header)


@torch.no_grad()
def evaluate_checkpoint(checkpoint_path: str | Path, *, device_id: int = 0, split: str = "val", num_scenes: int = 16, num_worlds: int = 8, video_path: str | Path | None = None, seed: int = 1234, lag_alpha: float = 1.0, delay_steps: int = 0) -> dict:
    device = torch.device(f"cuda:{device_id}")
    torch.cuda.set_device(device)
    stream = torch.cuda.current_stream(device)

    ckpt_path = Path(checkpoint_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model_spec = dict(ckpt["model_spec"])
    model_spec.setdefault("use_prev_action", False)
    env_spec = ckpt["env_spec"]
    provenance = ckpt.get("provenance", {})

    stack_n = int(model_spec["stack_n"])
    episode_step_limit = int(env_spec["episode_step_limit"])
    control_dt = float(env_spec["control_dt"])
    action_ema = float(env_spec.get("action_ema", 1.0))
    spec_header_path = _materialize_spec_header(env_spec)

    model = ActorCritic(**model_spec).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    stored_key = "val_scenes" if split == "val" else "train_scenes"
    if stored_key in env_spec and len(env_spec[stored_key]) >= num_scenes:
        scenes = list(env_spec[stored_key][:num_scenes])
    else:
        scenes = parse_scenes(split, num_scenes)
    while len(scenes) < num_worlds:
        scenes = scenes + scenes[: num_worlds - len(scenes)]

    env = HyperDrone(scenes, config=Config(num_worlds=num_worlds, spec_header=spec_header_path, device="cuda", dataset=env_spec["dataset"]), seed=seed, parameters=env_spec["parameters"], stream=stream.cuda_stream)

    try:
        total = env.total_instances
        H, W, C = env.observation_layout.shape
        obs = torch.empty((total, env.observation_dim), dtype=torch.float32, device=device)
        obs_hwc = obs.view(total, H, W, C)
        priv = torch.empty((total, env.observation_dim_privileged), dtype=torch.float32, device=device)
        rew = torch.empty((total,), dtype=torch.float32, device=device)
        term = torch.empty((total,), dtype=torch.bool, device=device)

        rounds = max(1, (len(scenes) + num_worlds - 1) // num_worlds)
        init_pos_errs, init_yaw_errs = [], []
        final_pos_errs, final_yaw_errs = [], []
        returns, term_flags, s10_list, s05_list, hold_fracs = [], [], [], [], []
        all_cmds, all_pos = [], []
        tiles_per_row = min(4, total)
        video_frames = []

        for r in range(rounds):
            if r > 0:
                env.rotate_scene()
            env.reset(None)
            env.observe(out=obs)
            env.observe_privileged(out=priv)

            ep_ret = torch.zeros((total,), dtype=torch.float32, device=device)
            ever_term = torch.zeros((total,), dtype=torch.bool, device=device)
            active = torch.ones((total,), dtype=torch.bool, device=device)
            last_priv = priv.clone()
            hold_steps = torch.zeros((total,), dtype=torch.float32, device=device)
            prev_act = torch.zeros((total, 4), dtype=torch.float32, device=device)
            filt_act = torch.zeros((total, 4), dtype=torch.float32, device=device)
            delay_queue = [torch.zeros((total, 4), dtype=torch.float32, device=device) for _ in range(delay_steps)]
            cmds_r = torch.empty((episode_step_limit, total, 4), dtype=torch.float32, device=device)
            pos_r = torch.empty((episode_step_limit, total, 3), dtype=torch.float32, device=device)

            init_pos_errs.append(torch.linalg.norm(priv[:, 0:3], dim=-1).cpu().numpy())
            init_yaw_errs.append((torch.atan2(priv[:, 6], priv[:, 3]).abs() * (180.0 / math.pi)).cpu().numpy())

            for step_i in range(episode_step_limit):
                if video_path is not None and r == 0:
                    obs_sub = obs_hwc[:tiles_per_row]
                    cur = obs_sub[:, :, :, 0:3].clamp(0.0, 1.0)
                    tgt = obs_sub[:, :, :, 3 * stack_n : 3 * (stack_n + 1)].clamp(0.0, 1.0)
                    dif = (cur - tgt).abs().clamp(0.0, 1.0)
                    mosaic = rearrange(torch.stack([cur, tgt, dif], dim=1), "t row h w c -> (row h) (t w) c")
                    frame_u8 = repeat((mosaic * 255.0).round().to(torch.uint8), "h w c -> (h r1) (w r2) c", r1=4, r2=4).cpu().numpy()
                    video_frames.append(frame_u8)

                mean, _, _, _ = model.actor(obs_hwc, prev_action=prev_act)
                raw_cmd = mean.clamp(-1.0, 1.0)
                cmd = ((1.0 - action_ema) * prev_act + action_ema * raw_cmd) if action_ema < 1.0 else raw_cmd
                prev_act = cmd

                if delay_steps > 0:
                    delay_queue.append(cmd)
                    delayed_cmd = delay_queue.pop(0)
                else:
                    delayed_cmd = cmd
                filt_act = ((1.0 - lag_alpha) * filt_act + lag_alpha * delayed_cmd) if lag_alpha < 1.0 else delayed_cmd

                cmds_r[step_i] = cmd
                pos_r[step_i] = priv[:, 0:3]

                env.step(filt_act.contiguous())
                env.rewards(out=rew)
                env.terminated(out=term)
                env.observe_privileged(out=priv)

                ep_ret = torch.where(active, ep_ret + rew, ep_ret)
                last_priv = torch.where(active.unsqueeze(-1), priv, last_priv)
                ever_term = ever_term | (active & term)
                active = active & (~term)

                pos_e = torch.linalg.norm(priv[:, 0:3], dim=-1)
                yaw_e = torch.atan2(priv[:, 6], priv[:, 3]).abs() * (180.0 / math.pi)
                if step_i >= episode_step_limit // 2:
                    hold_steps = hold_steps + (active & (pos_e < 0.10) & (yaw_e < 5.0)).to(torch.float32)

                env.observe(out=obs)

            f_pos = torch.linalg.norm(last_priv[:, 0:3], dim=-1)
            f_yaw = torch.atan2(last_priv[:, 6], last_priv[:, 3]).abs() * (180.0 / math.pi)
            s10 = (~ever_term) & (f_pos < 0.10) & (f_yaw < 5.0)
            s05 = (~ever_term) & (f_pos < 0.05) & (f_yaw < 3.0)

            final_pos_errs.append(f_pos.cpu().numpy())
            final_yaw_errs.append(f_yaw.cpu().numpy())
            returns.append(ep_ret.cpu().numpy())
            term_flags.append(ever_term.cpu().numpy())
            s10_list.append(s10.cpu().numpy())
            s05_list.append(s05.cpu().numpy())
            hold_fracs.append((hold_steps / float(max(1, episode_step_limit - episode_step_limit // 2))).cpu().numpy())
            all_cmds.append(cmds_r.cpu().numpy())
            all_pos.append(pos_r.cpu().numpy())

        if video_path is not None and video_frames:
            out_p = Path(video_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(out_p, video_frames, fps=max(10, int(round(1.0 / control_dt))))

        ip = np.concatenate(init_pos_errs)
        iy = np.concatenate(init_yaw_errs)
        fp = np.concatenate(final_pos_errs)
        fy = np.concatenate(final_yaw_errs)
        ret = np.concatenate(returns)
        tf = np.concatenate(term_flags).astype(np.float32)
        s10_arr = np.concatenate(s10_list)
        s05_arr = np.concatenate(s05_list)
        hf = np.concatenate(hold_fracs)

        cmds = np.concatenate(all_cmds, axis=1)
        pos = np.concatenate(all_pos, axis=1)
        ok = tf < 0.5
        half = episode_step_limit // 2
        if ok.any():
            a_ok = cmds[:, ok]
            da = np.diff(a_ok, axis=0)
            dda = np.diff(da, axis=0)
            a2 = a_ok[half:]
            da2 = da[half:]
            fft = np.fft.rfft(a_ok - a_ok.mean(axis=0, keepdims=True), axis=0)
            psd = np.abs(fft) ** 2
            freqs = np.fft.rfftfreq(episode_step_limit, d=control_dt)
            action_rate_l2 = float(np.linalg.norm(da, axis=-1).mean())
            settled_action_rate_l2 = float(np.linalg.norm(da2, axis=-1).mean())
            action_jerk_l2 = float(np.linalg.norm(dda, axis=-1).mean())
            hf_power_5hz = float(psd[freqs >= 5.0].sum() / (psd.sum() + 1e-12))
            settled_sign_flip_rate = float((np.sign(a2[:-1]) * np.sign(a2[1:]) < 0).mean())
        else:
            action_rate_l2 = settled_action_rate_l2 = action_jerk_l2 = hf_power_5hz = settled_sign_flip_rate = float("nan")
        settled_path_len_m = float(np.linalg.norm(np.diff(pos[half:, s10_arr], axis=0), axis=-1).sum(axis=0).mean()) if s10_arr.any() else float("nan")

        return {
            "split": split,
            "episodes": int(fp.size),
            "eval_seed": int(seed),
            "lag_alpha": float(lag_alpha),
            "delay_steps": int(delay_steps),
            "scenes": scenes,
            "init_pos_err_m": float(ip.mean()),
            "init_yaw_err_deg": float(iy.mean()),
            "final_pos_err_m": float(fp.mean()),
            "final_pos_err_p90_m": float(np.quantile(fp, 0.90)),
            "final_yaw_err_deg": float(fy.mean()),
            "final_yaw_err_p90_deg": float(np.quantile(fy, 0.90)),
            "return_mean": float(ret.mean()),
            "term_rate": float(tf.mean()),
            "success_10cm_5deg": float(s10_arr.astype(np.float32).mean()),
            "success_5cm_3deg": float(s05_arr.astype(np.float32).mean()),
            "hold_frac_second_half": float(hf.mean()),
            "action_rate_l2": action_rate_l2,
            "settled_action_rate_l2": settled_action_rate_l2,
            "action_jerk_l2": action_jerk_l2,
            "hf_power_5hz": hf_power_5hz,
            "settled_sign_flip_rate": settled_sign_flip_rate,
            "settled_path_len_m": settled_path_len_m,
            "provenance": {
                "checkpoint": str(ckpt_path.resolve()),
                "commit": provenance.get("commit"),
                "commit_time": provenance.get("commit_time"),
                "run": provenance.get("run"),
                "train_seed": provenance.get("seed"),
                "update": int(ckpt["update"]),
                "steps": int(ckpt["steps"]),
                "spec_header_sha256": env_spec["spec_header_sha256"],
                "episode_step_limit": episode_step_limit,
                "control_dt": control_dt,
                "action_ema": action_ema,
            },
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--num-scenes", type=int, default=16)
    parser.add_argument("--num-worlds", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--lag-alpha", type=float, default=1.0)
    parser.add_argument("--delay-steps", type=int, default=0)
    parser.add_argument("--video", type=str, default=None)
    args = parser.parse_args()
    metrics = evaluate_checkpoint(args.checkpoint, device_id=args.gpu, split=args.split, num_scenes=args.num_scenes, num_worlds=args.num_worlds, video_path=args.video, seed=args.seed, lag_alpha=args.lag_alpha, delay_steps=args.delay_steps)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
