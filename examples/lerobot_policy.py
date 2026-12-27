"""Optional CPU integration check for LeRobot 0.7.1 ACT and Diffusion.

Random weights and synthetic statistics for five joints plus a gripper.
No trained checkpoint, downloaded weights, cameras or robot are used.
"""

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

from chunkservo import Limits, Planner, joint_positions


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    features = dict(
        device="cpu",
        input_features={
            OBS_STATE: PolicyFeature(FeatureType.STATE, (6,)),
            OBS_ENV_STATE: PolicyFeature(FeatureType.ENV, (3,)),
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (6,))},
        n_action_steps=16,
        pretrained_backbone_weights=None,
    )
    stats = {
        ACTION: {
            "mean": torch.arange(6) * 0.005,
            "std": torch.full((6,), 0.01),
            "min": torch.full((6,), -0.02),
            "max": torch.full((6,), 0.02),
        }
    }
    for name in ("ACT", "Diffusion"):
        if name == "ACT":
            config = ACTConfig(
                **features,
                chunk_size=16,
                dim_model=32,
                n_heads=4,
                dim_feedforward=64,
                n_encoder_layers=1,
                n_decoder_layers=1,
                use_vae=False,
            )
            policy = ACTPolicy(config).eval()
            _, postprocess = make_act_pre_post_processors(config, stats)
            batch = {OBS_STATE: torch.zeros((1, 6)), OBS_ENV_STATE: torch.zeros((1, 3))}
        else:
            config = DiffusionConfig(
                **features,
                n_obs_steps=2,
                horizon=32,
                num_inference_steps=2,
                down_dims=(16, 32),
                diffusion_step_embed_dim=16,
            )
            policy = DiffusionPolicy(config).eval()
            _, postprocess = make_diffusion_pre_post_processors(config, stats)
            # Provide both observations explicitly, with an empty policy queue.
            batch = {OBS_STATE: torch.zeros((1, 2, 6)), OBS_ENV_STATE: torch.zeros((1, 2, 3))}

        predicted = policy.predict_action_chunk(batch)
        absolute = postprocess(predicted.clone())
        expected = predicted * 0.01 + stats[ACTION]["mean"] if name == "ACT" else predicted * 0.02
        torch.testing.assert_close(absolute, expected)
        q = joint_positions(absolute, width=6, axes=range(5))
        assert q.shape == (16, 5)
        planner = Planner([0.0] * 5, Limits(2.0, 12.0, 160.0), terminal="target", knot_dt=0.02)
        result = planner.submit(q, observed_at=0.0, now=0.08, period=0.02)
        assert result.accepted and result.skipped == 4 and planner.sample(0.3).holding
        print(
            name,
            tuple(absolute.shape),
            "->",
            q.shape,
            "skipped",
            result.skipped,
            "rest",
            result.rest_at,
        )


if __name__ == "__main__":
    main()
