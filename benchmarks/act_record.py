"""Measure CPU ACT output timing on prerecorded ALOHA simulator observations.

Optional benchmark dependencies and source revisions are in docs/latency.md.
The output is an ordinary Chunkservo trace. No simulation or robot is stepped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from chunkservo import Limits, Planner, Timeline, joint_positions

MODEL = "lerobot/act_aloha_sim_transfer_cube_human/resolve/27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f"
DATA = "datasets/lerobot/aloha_sim_transfer_cube_human/resolve/6a43d500f101255823a9d2b9dc244eeb01a2cd31"
STATS = "d1cf555d55ae82eb483cbfb8ca9cd93c9810f8c923aed65028e6593a12a9ac3c"
MODEL_FILES = {
    "config.json": "e4433428c1422c5a52049ade233d7d5e179545e6f0dfa7c381de88a047bf3e69",
    "model.safetensors": "6fe4fbeb8d5f9c5bf4a865c2d2385f67364816b197683757e580bc66a52aa7a2",
    "policy_postprocessor.json": "ee37b39ca2c4815e8645730c5668052409f3eaf0a04c110de7fd2a0d34220ae3",
    "policy_preprocessor.json": "80b14140aeb15df9b731ba93fbb5ede4aa1b64265855a59948e30ac84456d35a",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors": STATS,
    "policy_preprocessor_step_3_normalizer_processor.safetensors": STATS,
}
DATA_FILES = {
    "meta/info.json": "3fbcb7c176bed7cb429bc739d9d7451d1611551e7cb714e19b61a6453feedd85",
    "data/chunk-000/file-000.parquet": "8d02ba269356ed960741c3169e8106383b960583e9cd1e5960a0495580a9d6c2",
    "videos/observation.images.top/chunk-000/file-000.mp4": "e16528b7da7dd433a60cb0e17c59689fc834be43fc0f0b24586377c833fcd0de",
}
FPS = 50
STRIDE = 25
ARMS = [*range(6), *range(7, 13)]
LIMITS = dict(velocity=2, acceleration=12, jerk=160)
OPTIONS = dict(knot_dt=1 / FPS, horizon=99 / FPS, max_age=0.35)


def fetch(folder, path, files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        target = folder / Path(name).name
        if not target.exists():
            with urlopen(f"https://huggingface.co/{path}/{name}", timeout=180) as f:
                data = f.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected download for {name}")
            with target.open("xb") as f:
                f.write(data)
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected contents of {target}")


class Policy:
    def __init__(self, cache):
        path = cache / "model"
        fetch(path, MODEL, MODEL_FILES)
        torch.manual_seed(0)
        torch.set_num_threads(4)
        config = ACTConfig.from_pretrained(
            path,
            cli_overrides=["--device=cpu", "--pretrained_backbone_weights=null"],
            local_files_only=True,
        )
        config.device = "cpu"
        # The checkpoint already contains the vision encoder.
        config.pretrained_backbone_weights = None
        self.policy = ACTPolicy.from_pretrained(
            path, config=config, local_files_only=True, strict=True
        ).eval()
        self.pre, self.post = make_pre_post_processors(config, path)

    @torch.inference_mode()
    def __call__(self, image, state):
        batch = self.pre(
            {
                "observation.images.top": torch.from_numpy(image).permute(2, 0, 1).float() / 255,
                "observation.state": torch.as_tensor(state, dtype=torch.float32),
            }
        )
        output = self.post(self.policy.predict_action_chunk(batch))
        if output.shape != (1, 100, 14) or not torch.isfinite(output).all():
            raise ValueError("unexpected ACT output")
        return output[0]


def frames(cache):
    import av
    import pyarrow.parquet as pq

    path = cache / "data"
    fetch(path, DATA, DATA_FILES)
    info = json.loads((path / "info.json").read_text())
    names = info["features"]["action"]["names"]["motors"]
    if info["fps"] != FPS or info["features"]["observation.state"]["names"]["motors"] != names:
        raise ValueError("unexpected data layout")
    table = pq.ParquetFile(path / "file-000.parquet").read()
    samples = []
    with av.open(str(path / "file-000.mp4")) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if i == 400:
                break
            if i % STRIDE:
                continue
            row = table.slice(i, 1).to_pylist()[0]
            if (
                row["episode_index"] != 0
                or row["frame_index"] != i
                or abs(row["timestamp"] - i / FPS) > 1e-6
                or frame.pts * frame.time_base != i / FPS
            ):
                raise ValueError(f"timing mismatch at frame {i}")
            samples.append((frame.to_ndarray(format="rgb24"), row["observation.state"]))
    if len(samples) != 400 // STRIDE:
        raise ValueError("truncated input")
    return [names[i] for i in ARMS], samples


def record(policy, names, samples):
    q0 = np.asarray(samples[0][1])[ARMS].tolist()
    planner = Planner(q0, Limits(**LIMITS), **OPTIONS)
    trace = dict(q0=q0, axes=names, hz=FPS, limits=LIMITS, planner=OPTIONS, chunks=[])
    reasons = []
    policy(*samples[0])  # unmeasured warmup
    epoch = time.perf_counter()

    def now():
        return time.perf_counter() - epoch

    for i, sample in enumerate(samples):
        time.sleep(max(0.0, i * STRIDE / FPS - now()))
        # observed_at is the local handoff of an already decoded frame.
        observed_at = now()
        q = joint_positions(policy(*sample), width=14, axes=ARMS)
        received = now()
        packet = dict(observed_at=observed_at, now=received, period=1 / FPS, lead=0.02)
        proposal = planner.prepare(q, **packet)
        ready = now()
        reasons.append(planner.commit(proposal, now=ready).reason)
        trace["chunks"].append(dict(packet, ready_at=ready, positions=q.tolist()))
    if reasons != [u["reason"] for u in Timeline(trace).updates]:
        raise RuntimeError("recorded decisions did not replay")
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    trace = record(Policy(args.cache), *frames(args.cache))
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(trace, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(f"Recorded {len(trace['chunks'])} packets to {args.out}")
