"""veRL PPO entrypoint enabling Terrabox artifact-aware local credit."""
from __future__ import annotations

from pathlib import Path

import hydra
import verl
from verl.trainer.main_ppo import TaskRunner

from terrabox.evolution.artifact_credit_rl.verl_adapter import install_advantage_adapter

_CONFIG_DIR = Path(verl.__file__).resolve().parent / "trainer" / "config"


class ArtifactCreditTaskRunner(TaskRunner):
    """Install the advantage adapter inside veRL's remote driver actor."""

    def run(self, config) -> None:
        install_advantage_adapter()
        super().run(config)


def make_remote_task_runner(ray_module):
    return ray_module.remote(num_cpus=1)(ArtifactCreditTaskRunner)


@hydra.main(config_path=str(_CONFIG_DIR), config_name="ppo_trainer", version_base=None)
def main(config) -> None:
    import ray
    from verl.experimental.reward_loop import migrate_legacy_reward_impl
    from verl.trainer.main_ppo import run_ppo
    from verl.utils.device import auto_set_device

    auto_set_device(config)
    config = migrate_legacy_reward_impl(config)
    remote_task_runner = make_remote_task_runner(ray)
    run_ppo(config, task_runner_class=remote_task_runner)


if __name__ == "__main__":
    main()
