"""Read RGB frames from an image directory, video, or SceneFun3D LMDB asset."""

import json
from io import BytesIO
from pathlib import Path

import cv2
import imageio.v2 as imageio
import lmdb
import numpy as np


def read_images(source, max_samples=-1):
    """Yield (frame_id, RGB image) pairs, uniformly sampling when max_samples is positive."""
    source = Path(source)
    if source.suffix.lower() == ".lmdb":
        env = lmdb.open(str(source), subdir=source.is_dir(), readonly=True, lock=False, readahead=False)
        try:
            with env.begin() as txn:
                keys = json.loads(txn.get(b"__keys__").decode("utf-8"))
            if max_samples > 0 and len(keys) > max_samples:
                indices = np.linspace(0, len(keys) - 1, max_samples).round().astype(int)
                keys = [keys[index] for index in indices]
            for key in keys:
                with env.begin() as txn:
                    image = imageio.imread(BytesIO(txn.get(f"data:{key}".encode())))
                yield str(key), image[:, :, :3]
        finally:
            env.close()
    elif source.is_dir():
        paths = sorted(path for path in source.iterdir()
                       if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
        if paths:
            if max_samples > 0 and len(paths) > max_samples:
                indices = np.linspace(0, len(paths) - 1, max_samples).round().astype(int)
                paths = [paths[index] for index in indices]
            for path in paths:
                yield path.stem, imageio.imread(path)[:, :, :3]
        else:
            lmdb_paths = sorted(source.rglob("hires_wide.lmdb"))
            envs = {path: lmdb.open(str(path), subdir=True, readonly=True, lock=False, readahead=False)
                    for path in lmdb_paths}
            try:
                frames = []
                for path, env in envs.items():
                    with env.begin() as txn:
                        keys = json.loads(txn.get(b"__keys__").decode("utf-8"))
                    frames.extend((path, key) for key in keys)
                if max_samples > 0 and len(frames) > max_samples:
                    indices = np.linspace(0, len(frames) - 1, max_samples).round().astype(int)
                    frames = [frames[index] for index in indices]
                for path, key in frames:
                    with envs[path].begin() as txn:
                        image = imageio.imread(BytesIO(txn.get(f"data:{key}".encode())))
                    yield f"{path.parent.name}/{key}", image[:, :, :3]
            finally:
                for env in envs.values():
                    env.close()
    else:
        video = cv2.VideoCapture(str(source))
        try:
            count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            selected = None
            if max_samples > 0 and count > max_samples:
                selected = set(np.linspace(0, count - 1, max_samples).round().astype(int).tolist())
            elif max_samples > 0 and count <= 0:
                selected = set(range(max_samples))
            index = 0
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                if selected is None or index in selected:
                    yield str(index), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                index += 1
        finally:
            video.release()
