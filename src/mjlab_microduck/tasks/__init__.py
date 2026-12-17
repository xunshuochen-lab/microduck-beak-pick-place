from mjlab_microduck.train_hook import maybe_init_checkpoint, maybe_submit_to_hf_jobs

# `train <task> ... --hf-jobs` submits to HF Jobs and exits here, before any
# of the cfg imports below: this module is what mjlab's plugin loader pulls
# in, and it is the only train path no install order can take from us (see
# train_hook.py). A no-op without the flag.
maybe_submit_to_hf_jobs()
# `--init-checkpoint <path | hf://bundle>`: resume/warm-start from a shared training bundle
# (checkpoints.py, docs/training_checkpoints.md). A no-op without the flag.
maybe_init_checkpoint()

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


from .microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)
from .microduck_beak_pick_env_cfg import (
    make_microduck_beak_pick_env_cfg,
    MicroduckBeakPickRlCfg,
)
from .microduck_beak_place_env_cfg import (
    make_microduck_beak_place_env_cfg,
    make_microduck_beak_place_wide_env_cfg,
    make_microduck_beak_place_wide_ease_env_cfg,
    make_microduck_beak_place_wide_turn_env_cfg,
    MicroduckBeakPlaceRlCfg,
    MicroduckBeakPlaceWideRlCfg,
    MicroduckBeakPlaceWideTurnRlCfg,
)

# Standard velocity task
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(rough=True),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Beak pick-up — walk to a block, take it in the beak, stand up (simulation only).
# Teacher env: the actor also reads the block's true pose, so NOT in the 65-D family.
register_mjlab_task(
    task_id="Mjlab-BeakPick-Flat-MicroDuck",
    env_cfg=make_microduck_beak_pick_env_cfg(),
    play_env_cfg=make_microduck_beak_pick_env_cfg(play=True),
    rl_cfg=MicroduckBeakPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# ... and carry it to a box and let it fall in (the whole chain in one teacher).
register_mjlab_task(
    task_id="Mjlab-BeakPlace-Flat-MicroDuck",
    env_cfg=make_microduck_beak_place_env_cfg(),
    play_env_cfg=make_microduck_beak_place_env_cfg(play=True),
    rl_cfg=MicroduckBeakPlaceRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# ... in more situations, for the student: the block beside, behind or far, the box anywhere.
register_mjlab_task(
    task_id="Mjlab-BeakPlaceWide-Flat-MicroDuck",
    env_cfg=make_microduck_beak_place_wide_env_cfg(),
    play_env_cfg=make_microduck_beak_place_wide_env_cfg(play=True),
    rl_cfg=MicroduckBeakPlaceWideRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# ... with an eased start: only if the plain one loses the old skill in its first iterations.
register_mjlab_task(
    task_id="Mjlab-BeakPlaceWideEase-Flat-MicroDuck",
    env_cfg=make_microduck_beak_place_wide_ease_env_cfg(),
    play_env_cfg=make_microduck_beak_place_wide_ease_env_cfg(play=True),
    rl_cfg=MicroduckBeakPlaceWideRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
# ... turning with the block paid at once (continued from wide1b, which stood still with it).
register_mjlab_task(
    task_id="Mjlab-BeakPlaceWideTurn-Flat-MicroDuck",
    env_cfg=make_microduck_beak_place_wide_turn_env_cfg(),
    play_env_cfg=make_microduck_beak_place_wide_turn_env_cfg(play=True),
    rl_cfg=MicroduckBeakPlaceWideTurnRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
