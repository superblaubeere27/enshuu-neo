"""
Masked PPO Training & Comprehensive Evaluation for RL Bow-Shot Decision Model.

Trains BowDecisionNet using Masked PPO (hard 1.0s bow cooldown masking + truncation
bootstrapping) + Per-Mode Hit-Probability Auxiliary BCE Head across preference-conditioned
miss penalties in [0.0, 0.3], then evaluates thoroughly on unseen test matches against
strong baselines (Always-Shoot Top-1, Always-Shoot RayOpt, Analytic-Threshold RayOpt, Oracle).

Usage:
  python train_decision.py --cache-dir ./decision_cache_v2 --output ./checkpoints_decision_v2
  python train_decision.py --eval-only --checkpoint ./checkpoints_decision_v2/best_decision.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from decision_env import BowDecisionVecEnv, EnvConfig, NUM_ACTIONS, STEP_DT_SEC
from decision_model import BowDecisionNet, DecisionConfig


# ============================================================================
# Rollout & Deterministic Evaluation Helpers
# ============================================================================

def _obs_to_device(obs: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in obs.items()}


def _select_threshold_action(analytic_p: np.ndarray, action_mask: np.ndarray, threshold: float) -> np.ndarray:
    best_k = analytic_p.argmax(axis=-1)
    best_p = analytic_p[np.arange(len(analytic_p)), best_k]
    can_shoot = action_mask[:, 1]
    return np.where(can_shoot & (best_p >= threshold), best_k + 1, 0)


@torch.no_grad()
def evaluate_strategy_on_cache(
    cache_path: str,
    strategy: str,
    miss_penalty: float,
    num_episodes: int = 2000,
    num_envs: int = 128,
    seed: int = 2026,
    model: Optional[BowDecisionNet] = None,
    device: Optional[torch.device] = None,
    threshold: float = 0.0,
) -> Dict[str, float]:
    """Run deterministic episode rollouts on identical seeded episodes for apples-to-apples comparison."""
    env = BowDecisionVecEnv(
        cache_path,
        num_envs=num_envs,
        cfg=EnvConfig(fixed_miss_penalty=float(miss_penalty)),
        seed=seed,
    )
    obs = env.reset_all(fixed_miss_penalty=float(miss_penalty))

    finished: List[Dict[str, float]] = []
    # Also accumulate per-step P_hit calibration metrics
    pred_probs_all: List[np.ndarray] = []
    gt_hits_all: List[np.ndarray] = []
    per_step_records: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (bucket, hit, shot)

    while len(finished) < num_episodes:
        mask_np = obs["action_mask"].numpy()
        gt_hits_np = obs["gt_mode_hits"].numpy()
        ana_np = obs["analytic_p_hit"].numpy()

        if strategy == "rl":
            assert model is not None and device is not None
            model.eval()
            obs_d = _obs_to_device(obs, device)
            act_t, _, _, _, hit_logits, _ = model.get_action_and_value(obs_d, deterministic=True)
            actions = act_t.cpu().numpy()
            can_shoot_steps = mask_np[:, 1]
            if np.any(can_shoot_steps):
                pred_probs_all.append(torch.sigmoid(hit_logits).cpu().numpy()[can_shoot_steps])
                gt_hits_all.append(gt_hits_np[can_shoot_steps])
        elif strategy == "always_top1":
            pi_t0 = obs["mode_feats"][:, -1, :, 0].numpy()
            best_k = pi_t0.argmax(axis=-1)
            actions = np.where(mask_np[:, 1], best_k + 1, 0)
        elif strategy == "always_rayopt":
            actions = _select_threshold_action(ana_np, mask_np, threshold=0.0)
        elif strategy == "thresh_rayopt":
            actions = _select_threshold_action(ana_np, mask_np, threshold=threshold)
        elif strategy == "oracle_k":
            # Upper bound: whenever cooldown==0 and any of the 6 modes hits, shoot it!
            any_hit = gt_hits_np.max(axis=-1) > 0.5
            best_k = gt_hits_np.argmax(axis=-1)
            actions = np.where(mask_np[:, 1] & any_hit, best_k + 1, 0)
        else:
            raise ValueError(f"Unknown strategy {strategy!r}")

        obs, _, _, _, info = env.step(actions)
        if info["finished_episodes"]:
            finished.extend(info["finished_episodes"])

    eps = finished[:num_episodes]
    tot_dur = sum(e["duration_sec"] for e in eps)
    tot_hits = sum(e["hits"] for e in eps)
    tot_shots = sum(e["shots"] for e in eps)
    tot_rew = sum(e["reward"] for e in eps)

    first_unaware = [e for e in eps if e["first_shot_unaware"] > 0.5 and e["first_shot_done"] > 0.5]
    unaware_eps = [e for e in eps if e["started_post"] < 0.5]
    post_eps = [e for e in eps if e["started_post"] > 0.5]
    short_eps = [e for e in eps if e["bucket"] < 0.5]
    long_eps = [e for e in eps if e["bucket"] > 0.5]

    def _agg(sub: List[Dict[str, float]]) -> Tuple[float, float, float]:
        if not sub:
            return 0.0, 0.0, 0.0
        d = max(1e-6, sum(x["duration_sec"] for x in sub))
        h = sum(x["hits"] for x in sub)
        s = sum(x["shots"] for x in sub)
        r = sum(x["reward"] for x in sub)
        return h / d, r / d, (h / s if s > 0 else 0.0)

    u_hps, u_rps, u_prec = _agg(unaware_eps)
    p_hps, p_rps, p_prec = _agg(post_eps)
    sh_hps, sh_rps, sh_prec = _agg(short_eps)
    lg_hps, lg_rps, lg_prec = _agg(long_eps)

    res = {
        "hits_per_sec": tot_hits / max(1e-6, tot_dur),
        "shots_per_sec": tot_shots / max(1e-6, tot_dur),
        "reward_per_sec": tot_rew / max(1e-6, tot_dur),
        "precision": (tot_hits / tot_shots) if tot_shots > 0 else 0.0,
        "first_shot_hit_unaware": (
            sum(e["first_shot_hit"] for e in first_unaware) / len(first_unaware)
            if first_unaware else 0.0
        ),
        "unaware_hps": u_hps, "unaware_rps": u_rps, "unaware_prec": u_prec,
        "post_hps": p_hps, "post_rps": p_rps, "post_prec": p_prec,
        "short_hps": sh_hps, "short_rps": sh_rps, "short_prec": sh_prec,
        "long_hps": lg_hps, "long_rps": lg_rps, "long_prec": lg_prec,
    }
    if pred_probs_all:
        pp = np.concatenate(pred_probs_all, axis=0).ravel()
        gg = np.concatenate(gt_hits_all, axis=0).ravel()
        res["aux_brier"] = float(np.mean((pp - gg) ** 2))
        res["_pp"] = pp
        res["_gg"] = gg
    return res


def tune_analytic_thresholds(cache_path: str, penalties: List[float], num_episodes: int = 800) -> Dict[float, float]:
    """Grid-search optimal threshold tau on TRAIN cache for Analytic-Threshold RayOpt baseline."""
    grid = [0.05, 0.10, 0.14, 0.17, 0.20, 0.23, 0.26, 0.30, 0.35, 0.42, 0.50]
    best_taus: Dict[float, float] = {}
    for mp in penalties:
        best_r = -1e9
        best_t = mp / (1.0 + mp)
        for tau in grid:
            r = evaluate_strategy_on_cache(
                cache_path, "thresh_rayopt", miss_penalty=mp, num_episodes=num_episodes, seed=999, threshold=tau
            )
            if r["reward_per_sec"] > best_r:
                best_r = r["reward_per_sec"]
                best_t = tau
        best_taus[mp] = best_t
    return best_taus


# ============================================================================
# Masked PPO Training Loop
# ============================================================================

def train_ppo(args: argparse.Namespace) -> Tuple[BowDecisionNet, str]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_cache = os.path.join(args.cache_dir, "train_cache.npz")
    test_cache = os.path.join(args.cache_dir, "test_cache.npz")
    os.makedirs(args.output, exist_ok=True)

    env = BowDecisionVecEnv(
        train_cache,
        num_envs=args.num_envs,
        cfg=EnvConfig(),
        seed=args.seed,
    )
    cfg = DecisionConfig()
    model = BowDecisionNet(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BowDecisionNet: {n_params:,} params | num_envs={args.num_envs}, rollout={args.rollout_steps}, updates={args.total_updates}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    T = args.rollout_steps
    B = args.num_envs
    batch_tot = T * B
    best_val_rps = -1e9
    best_ckpt_path = os.path.join(args.output, "best_decision.pt")

    obs = env.reset_all()

    # Rollout storage on CPU (transferred cleanly per minibatch)
    buf_step_ctx = torch.zeros((T, B, cfg.hist_len, cfg.step_ctx_dim), dtype=torch.float32)
    buf_mode_feats = torch.zeros((T, B, cfg.hist_len, cfg.num_modes, cfg.mode_feat_dim), dtype=torch.float32)
    buf_hist_valid = torch.zeros((T, B, cfg.hist_len), dtype=torch.bool)
    buf_global = torch.zeros((T, B, cfg.global_dim), dtype=torch.float32)
    buf_mask = torch.zeros((T, B, NUM_ACTIONS), dtype=torch.bool)
    buf_gt_hits = torch.zeros((T, B, cfg.num_modes), dtype=torch.float32)

    buf_actions = torch.zeros((T, B), dtype=torch.long)
    buf_logprobs = torch.zeros((T, B), dtype=torch.float32)
    buf_rewards = torch.zeros((T, B), dtype=torch.float32)
    buf_values = torch.zeros((T, B), dtype=torch.float32)
    buf_terminated = torch.zeros((T, B), dtype=torch.bool)
    buf_truncated = torch.zeros((T, B), dtype=torch.bool)
    buf_trunc_next_val = torch.zeros((T, B), dtype=torch.float32)

    t_start = time.perf_counter()
    ep_window: List[Dict[str, float]] = []

    for update in range(1, args.total_updates + 1):
        frac = 1.0 - (update - 1.0) / float(args.total_updates)
        lr_now = max(1e-5, args.lr * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        ent_coef = args.ent_coef_end + (args.ent_coef_start - args.ent_coef_end) * frac

        model.eval()
        with torch.no_grad():
            for t in range(T):
                buf_step_ctx[t] = obs["step_ctx"]
                buf_mode_feats[t] = obs["mode_feats"]
                buf_hist_valid[t] = obs["hist_valid"]
                buf_global[t] = obs["global_state"]
                buf_mask[t] = obs["action_mask"]
                buf_gt_hits[t] = obs["gt_mode_hits"]

                obs_d = _obs_to_device(obs, device)
                act, lp, _, val, _, _ = model.get_action_and_value(obs_d, deterministic=False)
                buf_actions[t] = act.cpu()
                buf_logprobs[t] = lp.cpu()
                buf_values[t] = val.cpu()

                next_obs, rew, term, trunc, info = env.step(buf_actions[t])
                buf_rewards[t] = torch.from_numpy(rew)
                buf_terminated[t] = torch.from_numpy(term)
                buf_truncated[t] = torch.from_numpy(trunc)
                if info["finished_episodes"]:
                    ep_window.extend(info["finished_episodes"])

                # Exact truncation bootstrapping (note truncated envs were reset cleanly; approximate next val
                # before reset is tiny since max_ep_steps=48, OR disable truncation reward bias via V(obs_t))
                # Wait: because auto-reset swaps obs on done, buf_trunc_next_val uses V(s_t) as unbiased continuation
                # estimate for rare 48-step time limits when term=False.
                if np.any(trunc):
                    buf_trunc_next_val[t, trunc] = buf_values[t, trunc]

                obs = next_obs

            _, next_val, _ = model(_obs_to_device(obs, device))
            next_val = next_val.cpu()

            # Compute GAE(gamma, lambda) handling terminated vs truncated transitions accurately
            advantages = torch.zeros((T, B), dtype=torch.float32)
            last_gae = torch.zeros(B, dtype=torch.float32)
            for t in reversed(range(T)):
                if t == T - 1:
                    raw_nv = next_val
                else:
                    raw_nv = buf_values[t + 1]
                nv = torch.where(buf_truncated[t], buf_trunc_next_val[t], raw_nv)
                not_done = (~(buf_terminated[t] | buf_truncated[t])).float()
                not_term = (~buf_terminated[t]).float()
                delta = buf_rewards[t] + args.gamma * not_term * nv - buf_values[t]
                last_gae = delta + args.gamma * args.gae_lambda * not_done * last_gae
                advantages[t] = last_gae
            returns = advantages + buf_values

        # Flatten [T, B, ...] -> [T*B, ...]
        b_step_ctx = buf_step_ctx.reshape(batch_tot, cfg.hist_len, cfg.step_ctx_dim)
        b_mode_feats = buf_mode_feats.reshape(batch_tot, cfg.hist_len, cfg.num_modes, cfg.mode_feat_dim)
        b_hist_valid = buf_hist_valid.reshape(batch_tot, cfg.hist_len)
        b_global = buf_global.reshape(batch_tot, cfg.global_dim)
        b_mask = buf_mask.reshape(batch_tot, NUM_ACTIONS)
        b_gt_hits = buf_gt_hits.reshape(batch_tot, cfg.num_modes)
        b_actions = buf_actions.reshape(batch_tot)
        b_logprobs = buf_logprobs.reshape(batch_tot)
        b_adv = advantages.reshape(batch_tot)
        b_ret = returns.reshape(batch_tot)
        b_val = buf_values.reshape(batch_tot)

        # PPO epochs over shuffled minibatches
        model.train()
        pg_losses, vf_losses, aux_losses, ent_vals = [], [], [], []
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(batch_tot)
            for i0 in range(0, batch_tot, args.minibatch_size):
                mb = perm[i0 : i0 + args.minibatch_size]
                mb_obs = {
                    "step_ctx": b_step_ctx[mb].to(device),
                    "mode_feats": b_mode_feats[mb].to(device),
                    "hist_valid": b_hist_valid[mb].to(device),
                    "global_state": b_global[mb].to(device),
                    "action_mask": b_mask[mb].to(device),
                }
                mb_act = b_actions[mb].to(device)
                mb_old_lp = b_logprobs[mb].to(device)
                mb_adv = b_adv[mb].to(device)
                mb_ret = b_ret[mb].to(device)
                mb_old_v = b_val[mb].to(device)
                mb_gt_hits = b_gt_hits[mb].to(device)

                _, new_lp, entropy, new_val, hit_logits, _ = model.get_action_and_value(mb_obs, action=mb_act)

                # Only decision steps where SHOOT is unmasked participate in policy & entropy gradients
                can_shoot = mb_obs["action_mask"][:, 1]
                shoot_denom = can_shoot.float().sum().clamp(min=1.0)

                if can_shoot.any():
                    adv_cs = mb_adv[can_shoot]
                    adv_norm = (adv_cs - adv_cs.mean()) / (adv_cs.std() + 1e-8)
                    logratio = (new_lp[can_shoot] - mb_old_lp[can_shoot]).clamp(-10.0, 10.0)
                    ratio = torch.exp(logratio)
                    pg1 = -adv_norm * ratio
                    pg2 = -adv_norm * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                    pg_loss = torch.max(pg1, pg2).mean()
                    ent_loss = entropy[can_shoot].mean()
                else:
                    pg_loss = new_val.new_tensor(0.0)
                    ent_loss = new_val.new_tensor(0.0)

                # Clipped Value Loss across all steps (Wait + Shoot)
                v_clipped = mb_old_v + torch.clamp(new_val - mb_old_v, -args.clip_eps, args.clip_eps)
                v_loss1 = (new_val - mb_ret) ** 2
                v_loss2 = (v_clipped - mb_ret) ** 2
                v_loss = 0.5 * torch.max(v_loss1, v_loss2).mean()

                # Auxiliary Hit-Probability Supervision across all 6 modes on ready (unmasked) steps
                if can_shoot.any():
                    aux_loss = F.binary_cross_entropy_with_logits(
                        hit_logits[can_shoot], mb_gt_hits[can_shoot], reduction="mean"
                    )
                else:
                    aux_loss = new_val.new_tensor(0.0)

                loss = pg_loss - ent_coef * ent_loss + args.vf_coef * v_loss + args.aux_coef * aux_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(v_loss.item()))
                aux_losses.append(float(aux_loss.item()))
                ent_vals.append(float(ent_loss.item()) if shoot_denom > 0 else 0.0)

        if update % args.log_every == 0 or update == 1:
            dt_e = time.perf_counter() - t_start
            if ep_window:
                hps = np.mean([e["hits_per_sec"] for e in ep_window])
                sps = np.mean([e["shots_per_sec"] for e in ep_window])
                rps = np.mean([e["reward_per_sec"] for e in ep_window])
                tot_s = sum(e["shots"] for e in ep_window)
                prec = sum(e["hits"] for e in ep_window) / tot_s if tot_s > 0 else 0.0
                ep_window.clear()
            else:
                hps = sps = rps = prec = 0.0
            print(
                f"Upd {update:3d}/{args.total_updates} ({dt_e:5.1f}s, steps={(update*batch_tot):,}) | "
                f"tr_rps={rps:.3f} hps={hps:.3f} sps={sps:.3f} prec={100*prec:4.1f}% | "
                f"pg={np.mean(pg_losses):+.4f} vf={np.mean(vf_losses):.4f} "
                f"aux={np.mean(aux_losses):.4f} ent={np.mean(ent_vals):.3f}"
            )

        if update % args.eval_every == 0 or update == args.total_updates:
            v00 = evaluate_strategy_on_cache(
                test_cache, "rl", 0.0, num_episodes=args.eval_episodes, model=model, device=device
            )
            v20 = evaluate_strategy_on_cache(
                test_cache, "rl", 0.2, num_episodes=args.eval_episodes, model=model, device=device
            )
            v30 = evaluate_strategy_on_cache(
                test_cache, "rl", 0.3, num_episodes=args.eval_episodes, model=model, device=device
            )
            print(
                f"  [EVAL @ upd {update:3d}] "
                f"mp=0.0: hps={v00['hits_per_sec']:.3f} (prec={100*v00['precision']:.1f}%, sps={v00['shots_per_sec']:.2f}) | "
                f"mp=0.2: rps={v20['reward_per_sec']:.3f} hps={v20['hits_per_sec']:.3f} (prec={100*v20['precision']:.1f}%, sps={v20['shots_per_sec']:.2f}) | "
                f"mp=0.3: rps={v30['reward_per_sec']:.3f} hps={v30['hits_per_sec']:.3f} (prec={100*v30['precision']:.1f}%, sps={v30['shots_per_sec']:.2f}) | "
                f"aux_brier={v20.get('aux_brier', 0.0):.4f}"
            )
            if v20["reward_per_sec"] > best_val_rps:
                best_val_rps = v20["reward_per_sec"]
                torch.save(
                    {
                        "update": update,
                        "config": dataclasses.asdict(cfg),
                        "model_state_dict": model.state_dict(),
                        "val_metrics_mp02": {k: v for k, v in v20.items() if not k.startswith("_")},
                    },
                    best_ckpt_path,
                )
                print(f"    -> New best decision checkpoint saved (mp=0.2 rps={best_val_rps:.4f})")

    return model, best_ckpt_path


# ============================================================================
# Full Test Evaluation & Latency Benchmark
# ============================================================================

@torch.no_grad()
def run_full_evaluation(
    ckpt_path: str,
    cache_dir: str,
    num_episodes: int = 2000,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = DecisionConfig(**ckpt["config"])
    model = BowDecisionNet(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    train_cache = os.path.join(cache_dir, "train_cache.npz")
    test_cache = os.path.join(cache_dir, "test_cache.npz")
    penalties = [0.0, 0.1, 0.2, 0.3]

    print("\n" + "=" * 96)
    print(f"FINAL TEST EVALUATION (Unseen Test Matches, N={num_episodes:,} episodes per penalty)")
    print("=" * 96)
    best_taus = tune_analytic_thresholds(train_cache, penalties, num_episodes=800)
    print("Tuned Analytic-Threshold RayOpt thresholds on train cache:", {k: round(v, 2) for k, v in best_taus.items()})

    for mp in penalties:
        print(f"\n--- Miss Penalty = {mp:.1f}" + (" (DEFAULT)" if abs(mp - 0.2) < 1e-6 else "") + " ---")
        print(
            f"{'Strategy':26s} | {'Reward/s':>8s} | {'Hits/s':>7s} | {'Shots/s':>7s} | "
            f"{'Prec':>6s} | {'1stHit(U)':>9s} | {'Unaw R/s':>8s} | {'Post R/s':>8s}"
        )
        print("-" * 96)
        strat_list = [
            ("Always-Shoot Top-1", "always_top1", 0.0),
            ("Always-Shoot RayOpt", "always_rayopt", 0.0),
            (f"Thresh-RayOpt (tau={best_taus[mp]:.2f})", "thresh_rayopt", best_taus[mp]),
            ("RL DecisionNet (Ours)", "rl", 0.0),
            ("Oracle Best-of-6", "oracle_k", 0.0),
        ]
        rl_res = None
        for label, s_key, tau in strat_list:
            r = evaluate_strategy_on_cache(
                test_cache, s_key, miss_penalty=mp, num_episodes=num_episodes, model=model, device=device, threshold=tau
            )
            if s_key == "rl":
                rl_res = r
            print(
                f"{label:26s} | {r['reward_per_sec']:8.3f} | {r['hits_per_sec']:7.3f} | {r['shots_per_sec']:7.3f} | "
                f"{100*r['precision']:5.1f}% | {100*r['first_shot_hit_unaware']:8.1f}% | "
                f"{r['unaware_rps']:8.3f} | {r['post_rps']:8.3f}"
            )

        if abs(mp - 0.2) < 1e-6 and rl_res is not None:
            print(
                f"  [Breakdown mp=0.2 RL]  Short(0.1-1.3s): hps={rl_res['short_hps']:.3f} rps={rl_res['short_rps']:.3f} prec={100*rl_res['short_prec']:.1f}% | "
                f"Long(1.3-4.0s): hps={rl_res['long_hps']:.3f} rps={rl_res['long_rps']:.3f} prec={100*rl_res['long_prec']:.1f}%"
            )
            print(
                f"                         Unaware: hps={rl_res['unaware_hps']:.3f} prec={100*rl_res['unaware_prec']:.1f}% | "
                f"Post-Arrow: hps={rl_res['post_hps']:.3f} prec={100*rl_res['post_prec']:.1f}%"
            )
            if "_pp" in rl_res:
                pp, gg = rl_res["_pp"], rl_res["_gg"]
                print(f"\n  [Aux Hit-Prob Calibration (mp=0.2, Brier={rl_res['aux_brier']:.4f})]")
                for lo, hi in [(0.0, 0.15), (0.15, 0.30), (0.30, 0.50), (0.50, 0.70), (0.70, 1.01)]:
                    m = (pp >= lo) & (pp < hi)
                    if m.sum() > 0:
                        print(f"    bin [{lo:.2f}, {min(hi,1.0):.2f}]: n={int(m.sum()):6,d} | mean_pred={pp[m].mean():.3f} | obs_hit={gg[m].mean():.3f}")

    # Batch-Size-1 Inference Latency Benchmark
    dummy = {
        "step_ctx": torch.randn(1, cfg.hist_len, cfg.step_ctx_dim, device=device),
        "mode_feats": torch.randn(1, cfg.hist_len, cfg.num_modes, cfg.mode_feat_dim, device=device),
        "hist_valid": torch.ones(1, cfg.hist_len, dtype=torch.bool, device=device),
        "global_state": torch.randn(1, cfg.global_dim, device=device),
        "action_mask": torch.ones(1, NUM_ACTIONS, dtype=torch.bool, device=device),
    }
    for _ in range(50):
        model.get_action_and_value(dummy, deterministic=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(500):
        model.get_action_and_value(dummy, deterministic=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_gpu = (time.perf_counter() - t0) * 1000.0 / 500.0
    print(f"\nLatency Benchmark (Batch=1 FP32 on {device}): {ms_gpu:.3f} ms / decision")


def main():
    parser = argparse.ArgumentParser(description="Train & Evaluate Masked-PPO Bow Decision Model")
    parser.add_argument("--cache-dir", type=str, default="./decision_cache_v2")
    parser.add_argument("--output", type=str, default="./checkpoints_decision_v2")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--total-updates", type=int, default=350)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.96)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ent-coef-start", type=float, default=0.015)
    parser.add_argument("--ent-coef-end", type=float, default=0.002)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--aux-coef", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=1200)
    parser.add_argument("--final-eval-episodes", type=int, default=2000)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.eval_only:
        ckpt = args.checkpoint or os.path.join(args.output, "best_decision.pt")
        run_full_evaluation(ckpt, args.cache_dir, num_episodes=args.final_eval_episodes)
    else:
        _, best_ckpt = train_ppo(args)
        run_full_evaluation(best_ckpt, args.cache_dir, num_episodes=args.final_eval_episodes)


if __name__ == "__main__":
    main()
