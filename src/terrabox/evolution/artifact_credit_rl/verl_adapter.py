"""Driver-side veRL adapter; keeps veRL source and baseline estimator untouched."""
from __future__ import annotations

import json
import os
import time
from typing import Any


def install_advantage_adapter() -> None:
    """Wrap veRL's driver-side GRPO advantage calculation once per process."""
    from verl.trainer.ppo import ray_trainer

    if getattr(ray_trainer.compute_advantage, "_terrabox_artifact_credit", False):
        return
    original = ray_trainer.compute_advantage
    step_counter = [0]

    def compute_advantage(data, adv_estimator, *args, **kwargs):
        result = original(data, adv_estimator, *args, **kwargs)
        if str(adv_estimator).lower() not in {"grpo", "advantageestimator.grpo"}:
            return result
        batch = result.batch
        meta = result.non_tensor_batch
        if "terrabox_action_events" not in meta or "advantages" not in batch:
            return result
        from terrabox.evolution.artifact_credit_rl.credit import (
            build_depgpo_advantages,
            build_gigpo_advantages,
            build_gtpo_advantages,
            build_local_advantages,
        )

        events = meta["terrabox_action_events"]
        if hasattr(events, "tolist"):
            events = events.tolist()
        adv_base = os.environ.get("TERRABOX_ADV_BASE", "grpo").strip().lower()
        credit_mode = os.environ.get("TERRABOX_CREDIT_MODE", "salc").strip().lower()
        credit_weight = float(os.environ.get("TERRABOX_ARTIFACT_CREDIT_WEIGHT", "0.5"))
        min_reward_spread = float(os.environ.get("TERRABOX_GRPO_MIN_REWARD_SPREAD", "0.05"))
        fallback_advantages = batch["advantages"].clone()
        gated_noise_groups = 0
        max_reward_spread = 0.0
        if "token_level_rewards" in batch and (min_reward_spread > 0 or adv_base == "dr_grpo"):
            seq_rewards = batch["token_level_rewards"].sum(dim=-1)
            uids = meta.get("uid")
            if uids is None:
                uid_list = ["__all__"] * int(seq_rewards.shape[0])
            else:
                uid_list = uids.tolist() if hasattr(uids, "tolist") else list(uids)
            groups_by_uid: dict[Any, list[int]] = {}
            for row_idx, uid in enumerate(uid_list):
                groups_by_uid.setdefault(uid, []).append(row_idx)
            for row_indices in groups_by_uid.values():
                if len(row_indices) < 2:
                    continue
                vals = [float(seq_rewards[idx].item()) for idx in row_indices]
                spread = max(vals) - min(vals)
                max_reward_spread = max(max_reward_spread, spread)
                if adv_base == "dr_grpo":
                    mean_val = sum(vals) / len(vals)
                    for idx, val in zip(row_indices, vals, strict=True):
                        centered = float(val - mean_val)
                        mask_row = batch["response_mask"][idx].to(dtype=fallback_advantages.dtype)
                        fallback_advantages[idx] = mask_row * centered
                if min_reward_spread > 0 and spread < min_reward_spread:
                    gated_noise_groups += 1
                    for idx in row_indices:
                        fallback_advantages[idx] = 0.0
        if credit_mode == "grpo" or credit_weight <= 0.0:
            adjusted = fallback_advantages
            metrics = {
                "credit_mode": "grpo",
                "artifact_credit_groups": 0,
                "artifact_credit_tokens": 0,
            }
        elif credit_mode == "gtpo":
            gtpo_gamma = float(os.environ.get("TERRABOX_GTPO_GAMMA", "0.9"))
            adjusted, metrics = build_gtpo_advantages(
                events,
                batch["response_mask"],
                fallback_advantages,
                local_weight=credit_weight,
                gamma=gtpo_gamma,
            )
        elif credit_mode == "gigpo":
            gigpo_gamma = float(os.environ.get("TERRABOX_GIGPO_GAMMA", "0.9"))
            adjusted, metrics = build_gigpo_advantages(
                events,
                batch["response_mask"],
                fallback_advantages,
                local_weight=credit_weight,
                gamma=gigpo_gamma,
            )
        elif credit_mode == "depgpo":
            adjusted, metrics = build_depgpo_advantages(
                events,
                batch["response_mask"],
                fallback_advantages,
                local_weight=credit_weight,
            )
        else:
            adjusted, metrics = build_local_advantages(
                events,
                batch["response_mask"],
                fallback_advantages,
                local_weight=credit_weight,
            )
            metrics.setdefault("credit_mode", "salc")
        step_counter[0] += 1
        metrics["adv_base"] = adv_base
        metrics["step"] = step_counter[0]
        metrics["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        metrics["artifact_credit_weight"] = credit_weight
        metrics["min_reward_spread"] = min_reward_spread
        metrics["gated_noise_groups"] = gated_noise_groups
        metrics["episode_reward_spread_max"] = round(max_reward_spread, 6)
        metrics["nonzero_advantage_tokens"] = int((adjusted.abs() > 1e-8).sum().item())
        batch["advantages"] = adjusted
        batch["returns"] = adjusted
        trace_path = os.environ.get("TERRABOX_ARTIFACT_CREDIT_TRACE_PATH")
        if trace_path:
            from pathlib import Path

            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        return result

    compute_advantage._terrabox_artifact_credit = True
    ray_trainer.compute_advantage = compute_advantage
