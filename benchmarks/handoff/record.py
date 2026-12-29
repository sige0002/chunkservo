"""Record CPU ACT predictions for two pinned public demonstrations, no rollout."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

SOURCES = {
    "so": {
        "data": "datasets/lerobot/svla_so101_pickplace/resolve/f641879e22172be7e8161d5e6c1503c2d2feb657",
        "model": "samarth-shukla6/act-svla-so101-pickplace/resolve/c903979a9d73104d38f6daac5266962128a99219",
    },
    "arm": {
        "data": "datasets/enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot/resolve/c37b77992de5004bf0f6f582cbe2e369fc8f9fe4",
        "model": "enactic/act-openarm-2-cell-pick_up_cube_mujoco/resolve/27cbd9a205d2e006aef518a54a3c53cf8e421a13",
    },
}
STRIDE = 25


def fetch(cache, name):
    for line in Path(__file__).with_name("inputs.sha256").read_text().splitlines():
        digest, path = line.split()
        source, kind, tail = path.split("/", 2)
        if source != name:
            continue
        target = cache / path
        base = SOURCES[name][kind]
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(f"https://huggingface.co/{base}/{tail}", timeout=180) as f:
                with target.open("xb") as out:
                    shutil.copyfileobj(f, out)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected contents of {path}")


@torch.inference_mode()
def record(cache, name):
    root = cache / name
    out = root / "predictions.npz"
    if out.exists():
        raise FileExistsError(out)
    fetch(cache, name)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    path = root / "model"
    cfg = ACTConfig.from_pretrained(
        path,
        cli_overrides=["--device=cpu", "--pretrained_backbone_weights=null"],
        local_files_only=True,
    )
    cfg.device = "cpu"
    cfg.pretrained_backbone_weights = None
    policy = ACTPolicy.from_pretrained(path, config=cfg, local_files_only=True, strict=True).eval()
    pre, post = make_pre_post_processors(
        cfg, path, preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )
    data = root / "data"
    info = json.loads((data / "meta/info.json").read_text())
    cameras = list(cfg.image_features)
    table = pq.read_table(data / "data/chunk-000/file-000.parquet")
    episodes = pq.read_table(data / "meta/episodes/chunk-000/file-000.parquet")
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    frames = table["frame_index"].to_numpy()
    indices = table["episode_index"].to_numpy()
    if info["fps"] != 30 or not np.array_equal(table["index"].to_numpy(), np.arange(len(table))):
        raise ValueError("unexpected clock or frame order")
    np.testing.assert_allclose(table["timestamp"].to_numpy(), frames / 30, atol=2e-6, rtol=0)
    predictions, starts = [], []
    with contextlib.ExitStack() as stack:
        decoders = []
        for key in cameras:
            video = data / "videos" / key / "chunk-000/file-000.mp4"
            reader = stack.enter_context(av.open(str(video)))
            stream = reader.streams.video[0]
            stream.cctx.thread_count = 1
            if stream.frames != len(table) or stream.average_rate != 30:
                raise ValueError("unexpected video clock")
            decoders.append(reader.decode(stream))
            offsets = episodes[f"videos/{key}/from_timestamp"].to_numpy()
            np.testing.assert_allclose(
                offsets * 30, episodes["dataset_from_index"].to_numpy(), atol=1e-4, rtol=0
            )
        for i, images in enumerate(zip(*decoders, range(len(table)), strict=True)):
            if any(abs(im.time * 30 - i) > 1e-4 for im in images[:-1]):
                raise ValueError("unexpected image timestamp")
            if frames[i] % STRIDE:
                continue
            if not frames[i]:
                print(name, "episode", indices[i], flush=True)
                policy.reset()
            batch = {"observation.state": torch.from_numpy(state[i])}
            for key, image in zip(cameras, images[:-1], strict=True):
                pixels = image.to_ndarray(format="rgb24")
                batch[key] = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
            prediction = post(policy.predict_action_chunk(pre(batch)))
            if (
                prediction.shape != (1, 100, action.shape[1])
                or not torch.isfinite(prediction).all()
            ):
                raise ValueError("unexpected ACT output")
            predictions.append(prediction[0].numpy().copy())
            starts.append(i)
    with out.open("xb") as f:
        np.savez(
            f, starts=starts, predictions=predictions, action=action, indices=indices, frames=frames
        )
    print(name, "predictions", len(starts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--sources", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    args = parser.parse_args()
    for source in args.sources:
        record(args.cache, source)
