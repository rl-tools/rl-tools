"""High-performance single-GPU PyTorch PPO trainer for the kinematic target-frame task."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _import_metra():
    try:
        import metra
        return metra
    except ModuleNotFoundError:
        for parent in Path(__file__).resolve().parents:
            candidate = parent / "tools" / "metra"
            if (candidate / "metra" / "__init__.py").is_file():
                sys.path.insert(0, str(candidate))
                import metra
                return metra
    return None


_METRA = _import_metra()

from hyperdrone import Config, HyperDrone
from .eval import ACTION_EMA, ACTOR_HIDDEN, CAMERA_FOV, CRITIC_HIDDEN, EPISODE_STEP_LIMIT, INIT_LOG_STD, SPEC_HEADER, STACK_N, evaluate_checkpoint, parse_scenes, save_checkpoint
from .model import ActorCritic, extract_privileged_features


NUM_WORLDS = 8
TRAIN_SCENES = 64
EVAL_SCENES = 16
SCENE_ROTATE_UPDATES = 10
TOTAL_UPDATES = 750
ROLLOUT_STEPS = 24
UPDATE_EPOCHS = 3
MINIBATCH_SIZE = 2048
LR = 4.5e-4
LR_MIN_MULT = 0.15
CRITIC_LR_MULT = 2.5
WEIGHT_DECAY = 1e-4
GAMMA = 0.985
GAE_LAMBDA = 0.95
CLIP_COEF = 0.2
ENT_COEF = 0.00003
VF_COEF = 0.5
AUX_POSE_COEF = 0.40
TEACHER_COEF = 0.25
TEACHER_DECAY_FRAC = 0.45
CAPS_T_L2 = 0.32
CAPS_T_L1 = 0.18
CAPS_BETA = 0.03
CAPS_S_L2 = 0.06
CAPS_S_SIGMA = 0.01
CAPS_S_BATCH = 512
CAPS_WARMUP_FRAC = 0.50
TRAIN_LAG_MIN = 0.22
TRAIN_LAG_MAX = 1.0
TRAIN_DELAY1_PROB = 0.40
TRAIN_DELAY2_PROB = 0.15
MAX_GRAD_NORM = 0.5
TARGET_KL = 0.03
LOG_INTERVAL = 5
SAVE_INTERVAL = 25
METRA_PREFIX = "target_frame_ppo"
HALF_LOG2PI = 0.9189385332046727


def log_metra(metric: str, value) -> None:
    if _METRA is None:
        return
    url = os.environ.get("METRA_URL")
    if not url:
        return
    if "://" not in url:
        url = f"http://{url}"
    try:
        _METRA.log(metric, value, url=url)
    except Exception:
        pass


def gaussian_logprob_entropy(mean: torch.Tensor, log_std: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ls = log_std.clamp(-4.0, 1.0)
    std = ls.exp()
    z = (actions - mean) / std
    logp = (-0.5 * z * z - ls - HALF_LOG2PI).sum(dim=-1)
    ent = (0.5 + HALF_LOG2PI + ls).sum(dim=-1)
    return logp, ent


@torch.no_grad()
def compute_gae(rew: torch.Tensor, val: torch.Tensor, term: torch.Tensor, done: torch.Tensor, trunc: torch.Tensor, trunc_val: torch.Tensor, next_val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T, N = rew.shape
    adv = torch.empty_like(rew)
    last_gae = torch.zeros((N,), dtype=rew.dtype, device=rew.device)
    boot_all = (~term).to(rew.dtype)
    cont_all = (~done).to(rew.dtype)
    for t in range(T - 1, -1, -1):
        v_next_roll = next_val if t == T - 1 else val[t + 1]
        v_next = torch.where(trunc[t], trunc_val[t], v_next_roll)
        delta = rew[t] + GAMMA * boot_all[t] * v_next - val[t]
        last_gae = delta + GAMMA * GAE_LAMBDA * cont_all[t] * last_gae
        adv[t] = last_gae
    return adv, adv + val


def train(args: argparse.Namespace) -> None:
    if args.max_updates < 1:
        raise ValueError(f"--max-updates must be >= 1, got {args.max_updates}")
    total_updates = int(args.max_updates)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    stream = torch.cuda.current_stream(device)
    wall_start = time.perf_counter()

    train_scenes = parse_scenes("train", TRAIN_SCENES)
    val_scenes = parse_scenes("val", EVAL_SCENES)
    spec_source = SPEC_HEADER.read_text(encoding="utf-8")
    spec_sha256 = hashlib.sha256(spec_source.encode("utf-8")).hexdigest()

    t_env0 = time.perf_counter()
    env = HyperDrone(train_scenes, config=Config(num_worlds=NUM_WORLDS, spec_header=str(SPEC_HEADER), device="cuda", dataset="procthor"), seed=args.seed, parameters={"cameras": {"camera0": {"fov": CAMERA_FOV}}}, stream=stream.cuda_stream)
    t_env_init = time.perf_counter() - t_env0

    try:
        total_envs = env.total_instances
        H, W, C = env.observation_layout.shape
        control_dt = float(env.dt)
        resolved_parameters = env.parameters
        T = ROLLOUT_STEPS
        batch_size = T * total_envs
        minibatch_size = MINIBATCH_SIZE
        mbs_per_epoch = batch_size // minibatch_size
        H4, W4 = H // 4, W // 4
        H8, W8 = H4 // 2, W4 // 2

        model_spec = {"height": H, "width": W, "stack_n": STACK_N, "actor_hidden": ACTOR_HIDDEN, "critic_hidden": CRITIC_HIDDEN, "init_log_std": INIT_LOG_STD, "use_prev_action": True}
        env_spec = {
            "spec_header_source": spec_source,
            "spec_header_sha256": spec_sha256,
            "dataset": "procthor",
            "parameters": resolved_parameters,
            "episode_step_limit": EPISODE_STEP_LIMIT,
            "control_dt": control_dt,
            "camera_fov": CAMERA_FOV,
            "action_ema": ACTION_EMA,
            "train_scenes": train_scenes,
            "val_scenes": val_scenes,
        }
        provenance = {
            "commit": _METRA.default_commit() if _METRA is not None else None,
            "commit_time": _METRA.default_commit_time() if _METRA is not None else None,
            "run": _METRA.default_run() if _METRA is not None else None,
            "seed": int(args.seed),
            "total_updates": total_updates,
            "hyperparameters": {
                "num_worlds": NUM_WORLDS,
                "train_scenes": TRAIN_SCENES,
                "eval_scenes": EVAL_SCENES,
                "scene_rotate_updates": SCENE_ROTATE_UPDATES,
                "total_updates": total_updates,
                "rollout_steps": ROLLOUT_STEPS,
                "update_epochs": UPDATE_EPOCHS,
                "minibatch_size": MINIBATCH_SIZE,
                "lr": LR,
                "lr_min_mult": LR_MIN_MULT,
                "critic_lr_mult": CRITIC_LR_MULT,
                "weight_decay": WEIGHT_DECAY,
                "gamma": GAMMA,
                "gae_lambda": GAE_LAMBDA,
                "clip_coef": CLIP_COEF,
                "ent_coef": ENT_COEF,
                "vf_coef": VF_COEF,
                "aux_pose_coef": AUX_POSE_COEF,
                "teacher_coef": TEACHER_COEF,
                "teacher_decay_frac": TEACHER_DECAY_FRAC,
                "action_ema": ACTION_EMA,
                "caps_t_l2": CAPS_T_L2,
                "caps_t_l1": CAPS_T_L1,
                "caps_beta": CAPS_BETA,
                "caps_s_l2": CAPS_S_L2,
                "caps_s_sigma": CAPS_S_SIGMA,
                "caps_warmup_frac": CAPS_WARMUP_FRAC,
                "train_lag_min": TRAIN_LAG_MIN,
                "train_lag_max": TRAIN_LAG_MAX,
                "train_delay1_prob": TRAIN_DELAY1_PROB,
                "train_delay2_prob": TRAIN_DELAY2_PROB,
                "max_grad_norm": MAX_GRAD_NORM,
                "target_kl": TARGET_KL,
            },
            "cli_args": vars(args),
        }

        model = ActorCritic(**model_spec).to(device)
        actor_opt = torch.optim.AdamW(model.actor.parameters(), lr=LR, eps=1e-5, weight_decay=WEIGHT_DECAY)
        critic_opt = torch.optim.AdamW(model.critic.parameters(), lr=LR * CRITIC_LR_MULT, eps=1e-5, weight_decay=WEIGHT_DECAY)

        cv_mid_buf = torch.empty((T, total_envs, 2, 112, H4, W4), dtype=torch.bfloat16, device=device)
        cv_coarse_buf = torch.empty((T, total_envs, 2, 32, H8, W8), dtype=torch.bfloat16, device=device)
        prev_act_buf = torch.empty((T, total_envs, 4), dtype=torch.float32, device=device)
        prev_mean_buf = torch.empty((T, total_envs, 4), dtype=torch.float32, device=device)
        has_prev_buf = torch.empty((T, total_envs), dtype=torch.float32, device=device)
        priv_feat_buf = torch.empty((T, total_envs, 23), dtype=torch.float32, device=device)
        act_buf = torch.empty((T, total_envs, 4), dtype=torch.float32, device=device)
        logprob_buf = torch.empty((T, total_envs), dtype=torch.float32, device=device)
        val_buf = torch.empty((T, total_envs), dtype=torch.float32, device=device)
        rew_buf = torch.empty((T, total_envs), dtype=torch.float32, device=device)
        term_buf = torch.empty((T, total_envs), dtype=torch.bool, device=device)
        done_buf = torch.empty((T, total_envs), dtype=torch.bool, device=device)
        trunc_buf = torch.empty((T, total_envs), dtype=torch.bool, device=device)
        trunc_val_buf = torch.empty((T, total_envs), dtype=torch.float32, device=device)

        obs_step = torch.empty((total_envs, env.observation_dim), dtype=torch.float32, device=device)
        obs_step_hwc = obs_step.view(total_envs, H, W, C)
        priv_step = torch.empty((total_envs, env.observation_dim_privileged), dtype=torch.float32, device=device)
        ep_steps = torch.zeros((total_envs,), dtype=torch.int32, device=device)
        running_ret = torch.zeros((total_envs,), dtype=torch.float32, device=device)
        prev_action = torch.zeros((total_envs, 4), dtype=torch.float32, device=device)
        prev_mean = torch.zeros((total_envs, 4), dtype=torch.float32, device=device)
        exec_filt = torch.zeros((total_envs, 4), dtype=torch.float32, device=device)
        delayed_buf1 = torch.zeros((total_envs, 4), dtype=torch.float32, device=device)
        delayed_buf2 = torch.zeros((total_envs, 4), dtype=torch.float32, device=device)
        env_lag = torch.ones((total_envs, 1), dtype=torch.float32, device=device)
        env_delay = torch.zeros((total_envs, 1), dtype=torch.int32, device=device)

        def sample_actuator_dr(mask: torch.Tensor | None = None) -> None:
            nonlocal env_lag, env_delay
            r = torch.rand((total_envs, 1), device=device)
            new_delay = torch.where(r < TRAIN_DELAY2_PROB, torch.full_like(r, 2, dtype=torch.int32), torch.where(r < TRAIN_DELAY2_PROB + TRAIN_DELAY1_PROB, torch.ones_like(r, dtype=torch.int32), torch.zeros_like(r, dtype=torch.int32)))
            new_lag = torch.empty((total_envs, 1), device=device).uniform_(TRAIN_LAG_MIN, TRAIN_LAG_MAX)
            if mask is None:
                env_lag = new_lag
                env_delay = new_delay
            else:
                m = mask.unsqueeze(-1)
                env_lag = torch.where(m, new_lag, env_lag)
                env_delay = torch.where(m, new_delay, env_delay)

        sample_actuator_dr(None)
        env.reset(None)
        env.observe(out=obs_step)
        env.observe_privileged(out=priv_step)
        with torch.no_grad():
            pf_warm = extract_privileged_features(priv_step, ep_steps, EPISODE_STEP_LIMIT, exec_filt)
            model.actor(obs_step_hwc, prev_action=prev_action, forward_aux=False)
            model.critic(pf_warm)
        torch.cuda.synchronize(device)

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        total_params = sum(p.numel() for p in model.parameters())
        t_ready = time.perf_counter() - wall_start
        commit_short = (provenance["commit"] or "unknown")[:12]
        print(f"[init] gpu={args.gpu} envs={total_envs} obs={(H, W, C)} params={total_params:,} dt={control_dt} horizon={EPISODE_STEP_LIMIT} updates={total_updates} batch={batch_size} mb={minibatch_size} env_init={t_env_init:.2f}s ready={t_ready:.2f}s scenes={len(train_scenes)} commit={commit_short}", flush=True)

        global_steps = 0
        update_idx = 0
        train_metrics_path = out_dir / "metrics.jsonl"
        train_loop_start = time.perf_counter()

        while True:
            train_elapsed = time.perf_counter() - train_loop_start
            if update_idx >= total_updates or (args.time_budget > 0.0 and update_idx > 0 and train_elapsed >= args.time_budget):
                break

            update_idx += 1
            frac = min(1.0, float(update_idx - 1) / float(max(1, total_updates - 1)))
            lr_now = LR * (LR_MIN_MULT + (1.0 - LR_MIN_MULT) * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in actor_opt.param_groups:
                pg["lr"] = lr_now
            for pg in critic_opt.param_groups:
                pg["lr"] = lr_now * CRITIC_LR_MULT

            t_roll0 = time.perf_counter()
            trunc_val_buf.zero_()
            ep_stats_acc = torch.zeros((6,), dtype=torch.float32, device=device)

            with torch.no_grad():
                for step_i in range(T):
                    pf = extract_privileged_features(priv_step, ep_steps, EPISODE_STEP_LIMIT, exec_filt)
                    priv_feat_buf[step_i].copy_(pf)
                    prev_act_buf[step_i].copy_(prev_action)
                    prev_mean_buf[step_i].copy_(prev_mean)
                    has_prev_buf[step_i].copy_((ep_steps > 0).to(torch.float32))

                    mean, _, cv_mid, cv_coarse = model.actor(obs_step_hwc, prev_action=prev_action, forward_aux=False)
                    cv_mid_buf[step_i].copy_(cv_mid.view(total_envs, 2, 112, H4, W4))
                    cv_coarse_buf[step_i].copy_(cv_coarse.view(total_envs, 2, 32, H8, W8))
                    val_buf[step_i].copy_(model.critic(pf))

                    std = model.actor.log_std.clamp(-4.0, 1.0).exp()
                    act = mean + std * torch.randn_like(mean)
                    logp, _ = gaussian_logprob_entropy(mean, model.actor.log_std, act)
                    act_buf[step_i].copy_(act)
                    logprob_buf[step_i].copy_(logp)

                    raw_cmd = act.clamp(-1.0, 1.0)
                    cmd = ((1.0 - ACTION_EMA) * prev_action + ACTION_EMA * raw_cmd) if ACTION_EMA < 1.0 else raw_cmd
                    delayed_cmd = torch.where(env_delay == 2, delayed_buf2, torch.where(env_delay == 1, delayed_buf1, cmd))
                    delayed_buf2 = delayed_buf1
                    delayed_buf1 = cmd
                    exec_filt = (1.0 - env_lag) * exec_filt + env_lag * delayed_cmd

                    env.step(exec_filt.contiguous())
                    env.rewards(out=rew_buf[step_i])
                    env.terminated(out=term_buf[step_i])
                    env.observe_privileged(out=priv_step)

                    ep_steps.add_(1)
                    running_ret.add_(rew_buf[step_i])
                    is_term = term_buf[step_i]
                    is_trunc = (~is_term) & (ep_steps >= EPISODE_STEP_LIMIT)
                    is_done = is_term | is_trunc
                    trunc_buf[step_i].copy_(is_trunc)
                    done_buf[step_i].copy_(is_done)

                    flags = torch.stack([is_done.any(), is_trunc.any()]).cpu().tolist()
                    has_done, has_trunc = bool(flags[0]), bool(flags[1])
                    if has_done:
                        pos_err = torch.linalg.norm(priv_step[:, 0:3], dim=-1)
                        yaw_err = torch.atan2(priv_step[:, 6], priv_step[:, 3]).abs() * (180.0 / math.pi)
                        succ = (~is_term) & (pos_err < 0.10) & (yaw_err < 5.0)
                        dm = is_done.to(torch.float32)
                        ep_stats_acc[0] += (running_ret * dm).sum()
                        ep_stats_acc[1] += (pos_err * dm).sum()
                        ep_stats_acc[2] += (yaw_err * dm).sum()
                        ep_stats_acc[3] += is_term.to(torch.float32).sum()
                        ep_stats_acc[4] += (succ.to(torch.float32) * dm).sum()
                        ep_stats_acc[5] += dm.sum()
                    if has_trunc:
                        trunc_pf = extract_privileged_features(priv_step, ep_steps, EPISODE_STEP_LIMIT, exec_filt)
                        trunc_val_buf[step_i].copy_(model.critic(trunc_pf))

                    ep_steps = torch.where(is_done, torch.zeros_like(ep_steps), ep_steps)
                    running_ret = torch.where(is_done, torch.zeros_like(running_ret), running_ret)
                    prev_action = torch.where(is_done.unsqueeze(-1), torch.zeros_like(prev_action), cmd)
                    prev_mean = torch.where(is_done.unsqueeze(-1), torch.zeros_like(prev_mean), mean.clamp(-1.0, 1.0))
                    exec_filt = torch.where(is_done.unsqueeze(-1), torch.zeros_like(exec_filt), exec_filt)
                    delayed_buf1 = torch.where(is_done.unsqueeze(-1), torch.zeros_like(delayed_buf1), delayed_buf1)
                    delayed_buf2 = torch.where(is_done.unsqueeze(-1), torch.zeros_like(delayed_buf2), delayed_buf2)
                    if has_done:
                        sample_actuator_dr(is_done)
                        env.reset(done_buf[step_i])
                    env.observe(out=obs_step)
                    if has_done:
                        env.observe_privileged(out=priv_step)

                next_pf = extract_privileged_features(priv_step, ep_steps, EPISODE_STEP_LIMIT, exec_filt)
                next_val = model.critic(next_pf)
                adv_buf, ret_buf = compute_gae(rew_buf, val_buf, term_buf, done_buf, trunc_buf, trunc_val_buf, next_val)

                cv_mid_flat = cv_mid_buf.view(batch_size, 2, 112, H4, W4)
                cv_coarse_flat = cv_coarse_buf.view(batch_size, 2, 32, H8, W8)
                prev_act_flat = prev_act_buf.view(batch_size, 4)
                prev_mean_flat = prev_mean_buf.view(batch_size, 4)
                has_prev_flat = has_prev_buf.view(batch_size)
                priv_flat = priv_feat_buf.view(batch_size, 23)
                act_flat = act_buf.view(batch_size, 4)
                old_logp_flat = logprob_buf.view(batch_size)
                val_flat = val_buf.view(batch_size)
                adv_flat = adv_buf.view(batch_size)
                ret_flat = ret_buf.view(batch_size)

                adv_norm_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std(unbiased=False) + 1e-8)
                ret_var = ret_flat.var(unbiased=False).clamp_min(1e-8)
                explained_var = float((1.0 - (ret_flat - val_flat).pow(2).mean() / ret_var).item())
                step_rew = float(rew_buf.mean().item())
                g_ep = ep_stats_acc.cpu().tolist()
            t_roll = time.perf_counter() - t_roll0

            t_upd0 = time.perf_counter()
            pg_list, vl_list, ent_list, kl_list, cf_list = [], [], [], [], []
            early_stopped = False
            teacher_w_now = TEACHER_COEF * (1.0 - frac / TEACHER_DECAY_FRAC) if frac < TEACHER_DECAY_FRAC else 0.0
            caps_scale = 0.25 + 0.75 * min(1.0, frac / CAPS_WARMUP_FRAC) if CAPS_WARMUP_FRAC > 0.0 else 1.0

            for _ in range(UPDATE_EPOCHS):
                perm = torch.randperm(batch_size, device=device)
                epoch_stats = torch.zeros((5,), dtype=torch.float32, device=device)
                for start in range(0, mbs_per_epoch * minibatch_size, minibatch_size):
                    idx = perm[start : start + minibatch_size]
                    mb_mid = cv_mid_flat[idx].view(-1, 112, H4, W4)
                    mb_coarse = cv_coarse_flat[idx].view(-1, 32, H8, W8)
                    mb_prev_act = prev_act_flat[idx]
                    mb_prev_mean = prev_mean_flat[idx]
                    mb_has_prev = has_prev_flat[idx]
                    mb_priv = priv_flat[idx]
                    mb_act = act_flat[idx]
                    mb_old_logp = old_logp_flat[idx]
                    mb_adv = adv_norm_flat[idx]
                    mb_ret = ret_flat[idx]

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        mean, aux_pred = model.actor.forward_cv(mb_mid, mb_coarse, prev_action=mb_prev_act, forward_aux=True)
                    v_pred = model.critic(mb_priv)

                    new_logp, entropy = gaussian_logprob_entropy(mean, model.actor.log_std, mb_act)
                    log_ratio = new_logp - mb_old_logp
                    ratio = log_ratio.exp()
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * ratio.clamp(1.0 - CLIP_COEF, 1.0 + CLIP_COEF)
                    pg_loss = torch.max(pg1, pg2).mean()
                    ent_loss = entropy.mean()

                    aux_tgt = torch.stack([mb_priv[:, 3] * 2.0, mb_priv[:, 4] * 2.0, mb_priv[:, 5] * 2.0, -mb_priv[:, 8] * 1.9098593], dim=-1)
                    aux_loss = 0.5 * (aux_pred - aux_tgt).pow(2).sum(dim=-1).mean()

                    actor_loss = pg_loss - ENT_COEF * ent_loss + AUX_POSE_COEF * aux_loss
                    if teacher_w_now > 0.0:
                        teach_tgt = torch.stack([mb_priv[:, 3] * 2.5, mb_priv[:, 4] * 2.5, mb_priv[:, 5] * 2.5, -mb_priv[:, 8] * 2.5], dim=-1).clamp(-1.0, 1.0)
                        teach_loss = 0.5 * (mean - teach_tgt).pow(2).sum(dim=-1).mean()
                        actor_loss = actor_loss + teacher_w_now * teach_loss

                    denom = mb_has_prev.sum().clamp_min(1.0)
                    caps_t_l2 = (0.5 * (mean - mb_prev_mean).pow(2).sum(dim=-1) * mb_has_prev).sum() / denom
                    caps_t_l1 = (F.smooth_l1_loss(mean, mb_prev_mean, beta=CAPS_BETA, reduction="none").sum(dim=-1) * mb_has_prev).sum() / denom
                    actor_loss = actor_loss + caps_scale * (CAPS_T_L2 * caps_t_l2 + CAPS_T_L1 * caps_t_l1)

                    if CAPS_S_L2 > 0.0:
                        n_s = min(CAPS_S_BATCH, minibatch_size)
                        mid_s = cv_mid_flat[idx[:n_s]].view(-1, 112, H4, W4)
                        coarse_s = cv_coarse_flat[idx[:n_s]].view(-1, 32, H8, W8)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            mean_noisy, _ = model.actor.forward_cv(mid_s + CAPS_S_SIGMA * torch.randn_like(mid_s), coarse_s + CAPS_S_SIGMA * torch.randn_like(coarse_s), prev_action=mb_prev_act[:n_s], forward_aux=False)
                        caps_s = 0.5 * (mean_noisy - mean[:n_s].detach()).pow(2).sum(dim=-1).mean()
                        actor_loss = actor_loss + (caps_scale * CAPS_S_L2) * caps_s

                    v_loss = 0.5 * (v_pred - mb_ret).pow(2).mean()

                    actor_opt.zero_grad(set_to_none=True)
                    critic_opt.zero_grad(set_to_none=True)
                    (actor_loss + VF_COEF * v_loss).backward()
                    nn.utils.clip_grad_norm_(model.actor.parameters(), MAX_GRAD_NORM)
                    nn.utils.clip_grad_norm_(model.critic.parameters(), MAX_GRAD_NORM * 2.0)
                    actor_opt.step()
                    critic_opt.step()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        clip_frac = ((ratio - 1.0).abs() > CLIP_COEF).to(torch.float32).mean()
                        epoch_stats[0] += pg_loss
                        epoch_stats[1] += approx_kl
                        epoch_stats[2] += clip_frac
                        epoch_stats[3] += ent_loss
                        epoch_stats[4] += v_loss

                ep_vals = (epoch_stats / float(mbs_per_epoch)).cpu().tolist()
                pg_list.append(float(ep_vals[0]))
                kl_list.append(float(ep_vals[1]))
                cf_list.append(float(ep_vals[2]))
                ent_list.append(float(ep_vals[3]))
                vl_list.append(float(ep_vals[4]))
                if TARGET_KL > 0.0 and float(ep_vals[1]) > TARGET_KL:
                    early_stopped = True
                    break

            if SCENE_ROTATE_UPDATES > 0 and (update_idx % SCENE_ROTATE_UPDATES == 0):
                env.rotate_scene()
                env.reset(None)
                ep_steps.zero_()
                running_ret.zero_()
                prev_action.zero_()
                prev_mean.zero_()
                exec_filt.zero_()
                delayed_buf1.zero_()
                delayed_buf2.zero_()
                sample_actuator_dr(None)
                env.observe(out=obs_step)
                env.observe_privileged(out=priv_step)
                torch.cuda.synchronize(device)

            t_upd = time.perf_counter() - t_upd0
            global_steps += batch_size

            cnt = g_ep[5]
            mean_ret = g_ep[0] / cnt if cnt > 0 else float("nan")
            mean_pos = g_ep[1] / cnt if cnt > 0 else float("nan")
            mean_yaw = g_ep[2] / cnt if cnt > 0 else float("nan")
            term_rate = g_ep[3] / cnt if cnt > 0 else float("nan")
            succ_rate = g_ep[4] / cnt if cnt > 0 else float("nan")
            kl_mean = float(np.mean(kl_list))
            cf_mean = float(np.mean(cf_list))
            pg_mean = float(np.mean(pg_list))
            vl_mean = float(np.mean(vl_list))
            ent_mean = float(np.mean(ent_list))
            std_vec = model.actor.log_std.detach().clamp(-4.0, 1.0).exp().cpu().tolist()
            sps = batch_size / max(1e-6, t_roll + t_upd)
            env_sps = batch_size / max(1e-6, t_roll)
            train_elapsed_now = time.perf_counter() - train_loop_start

            record = {
                "update": update_idx,
                "steps": global_steps,
                "train_elapsed_s": round(train_elapsed_now, 2),
                "sps": round(sps, 1),
                "env_sps": round(env_sps, 1),
                "t_roll_s": round(t_roll, 3),
                "t_upd_s": round(t_upd, 3),
                "step_rew": round(step_rew, 4),
                "ep_ret": round(mean_ret, 3) if not math.isnan(mean_ret) else None,
                "ep_pos_m": round(mean_pos, 4) if not math.isnan(mean_pos) else None,
                "ep_yaw_deg": round(mean_yaw, 2) if not math.isnan(mean_yaw) else None,
                "ep_term": round(term_rate, 4) if not math.isnan(term_rate) else None,
                "ep_succ": round(succ_rate, 4) if not math.isnan(succ_rate) else None,
                "ev": round(explained_var, 4),
                "kl": round(kl_mean, 5),
                "clip_frac": round(cf_mean, 4),
                "pg_loss": round(pg_mean, 5),
                "v_loss": round(vl_mean, 4),
                "ent": round(ent_mean, 3),
                "lr": round(lr_now, 7),
                "teacher_w": round(teacher_w_now, 5),
                "caps_scale": round(caps_scale, 4),
                "std": [round(float(s), 3) for s in std_vec],
                "kl_stop": early_stopped,
            }
            with train_metrics_path.open("a") as f:
                f.write(json.dumps(record) + "\n")

            if update_idx == 1 or update_idx % LOG_INTERVAL == 0:
                print(f"u={update_idx:04d}/{total_updates:04d} t={train_elapsed_now:5.1f}s steps={global_steps/1e6:5.2f}M sps={sps:6.0f} (env={env_sps:6.0f}) rew={step_rew:+.3f} ret={mean_ret:6.1f} pos={mean_pos:.3f}m yaw={mean_yaw:5.1f}deg succ={succ_rate:.2f} term={term_rate:.2f} ev={explained_var:.3f} kl={kl_mean:.4f} std={[round(float(s), 2) for s in std_vec]}", flush=True)

            if SAVE_INTERVAL > 0 and update_idx % SAVE_INTERVAL == 0:
                save_checkpoint(out_dir / "latest.pt", model, model_spec=model_spec, env_spec=env_spec, provenance=provenance, update=update_idx, steps=global_steps)

        final_ckpt = out_dir / "final.pt"
        save_checkpoint(final_ckpt, model, model_spec=model_spec, env_spec=env_spec, provenance=provenance, update=update_idx, steps=global_steps)
        train_sec = round(time.perf_counter() - train_loop_start, 2)
        log_metra(f"{METRA_PREFIX}/steps", global_steps)
        log_metra(f"{METRA_PREFIX}/train_seconds", train_sec)
        log_metra(f"{METRA_PREFIX}/sps", round(global_steps / max(1e-6, train_sec), 1))
    finally:
        env.close()

    if args.eval_after:
        val_metrics = evaluate_checkpoint(final_ckpt, device_id=args.gpu, split="val", num_scenes=EVAL_SCENES, num_worlds=NUM_WORLDS, video_path=out_dir / "eval_val.mp4", seed=args.seed + 9999)
        train_eval = evaluate_checkpoint(final_ckpt, device_id=args.gpu, split="train", num_scenes=EVAL_SCENES, num_worlds=NUM_WORLDS, seed=args.seed + 8888)
        summary = {"provenance": {**provenance, "update": update_idx, "steps": global_steps, "train_seconds": train_sec}, "train_eval": train_eval, "val_eval": val_metrics}
        (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
        print("[eval train]", json.dumps(train_eval), flush=True)
        print("[eval val]  ", json.dumps(val_metrics), flush=True)
        log_metra(f"{METRA_PREFIX}/val_pos_err_m", val_metrics["final_pos_err_m"])
        log_metra(f"{METRA_PREFIX}/val_yaw_err_deg", val_metrics["final_yaw_err_deg"])
        log_metra(f"{METRA_PREFIX}/val_success", val_metrics["success_10cm_5deg"])
        log_metra(f"{METRA_PREFIX}/val_success_5cm", val_metrics["success_5cm_3deg"])
        log_metra(f"{METRA_PREFIX}/val_term_rate", val_metrics["term_rate"])
        log_metra(f"{METRA_PREFIX}/val_hold_frac", val_metrics["hold_frac_second_half"])
        log_metra(f"{METRA_PREFIX}/val_action_rate", val_metrics["action_rate_l2"])
        log_metra(f"{METRA_PREFIX}/val_settled_action_rate", val_metrics["settled_action_rate_l2"])
        log_metra(f"{METRA_PREFIX}/val_hf_power_5hz", val_metrics["hf_power_5hz"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=str, default="/vm/data/rl-tools/target_frame_ppo")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-updates", type=int, default=TOTAL_UPDATES)
    p.add_argument("--time-budget", type=float, default=0.0, help="optional post-initialization runtime cap in seconds (0 = disabled)")
    p.add_argument("--eval-after", action=argparse.BooleanOptionalAction, default=True)
    return p


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
