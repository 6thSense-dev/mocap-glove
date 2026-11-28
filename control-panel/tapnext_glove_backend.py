"""Optional offline BootsTAPIR inference on a fixed RGB crop."""

from pathlib import Path
import sys
from threading import Lock

import cv2
import numpy as np


SOURCE_SIZE = 160
CHECKPOINT = "causal_bootstapir_checkpoint.pt"
_IMPORT_LOCK = Lock()


class BootsTapirBackend:
    """Maintain one causal model state for known points on the glove."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self._torch = None
        self._model = None
        self._shape = None
        self._scale = None
        self._queries = None
        self._context = None

    def available(self):
        return (
            (self.folder / CHECKPOINT).is_file()
            and (self.folder / "source" / "tapnet" / "torch" / "tapir_model.py").is_file()
            and (self.folder / "dependencies" / "tree" / "__init__.py").is_file()
            and (self.folder / "dependencies" / "einshape" / "__init__.py").is_file()
        )

    def _load(self):
        if self._model is not None:
            return
        if not self.available():
            raise RuntimeError("Offline BootsTAPIR assets are unavailable.")
        import torch

        if not torch.backends.mps.is_available():
            raise RuntimeError("BootsTAPIR requires Apple Metal acceleration.")
        source = str(self.folder / "source")
        dependencies = str(self.folder / "dependencies")
        with _IMPORT_LOCK:
            sys.path[:0] = [source, dependencies]
            try:
                from tapnet.torch import tapir_model
            finally:
                sys.path.remove(dependencies)
                sys.path.remove(source)
        weights = torch.load(self.folder / CHECKPOINT, map_location="cpu", weights_only=True)
        model = tapir_model.TAPIR(
            pyramid_level=1, use_casual_conv=True, num_pips_iter=2, initial_resolution=(SOURCE_SIZE, SOURCE_SIZE)
        )
        model.load_state_dict(weights)
        del weights
        self._model = model.eval().to("mps")
        self._torch = torch

    @staticmethod
    def _image_shape(rgb):
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 2:
            raise ValueError("Expected a uint8 RGB image.")
        return rgb.shape[:2]

    def _video(self, rgb):
        resized = cv2.resize(rgb, (SOURCE_SIZE, SOURCE_SIZE), interpolation=cv2.INTER_AREA)
        return self._torch.from_numpy(resized).to("mps")[None, None].float().div_(127.5).sub_(1.0)

    def reset(self, rgb, pixels):
        """Set query points using native x,y coordinates in the current crop."""
        self._shape = self._scale = self._queries = self._context = None
        shape = self._image_shape(rgb)
        points = np.asarray(pixels, dtype=np.float32)
        if (points.ndim != 2 or points.shape[1] != 2 or not 1 <= len(points) <= 64
                or not np.isfinite(points).all() or np.any(points < 0)
                or np.any(points >= np.asarray(shape[::-1]))):
            raise ValueError("BootsTAPIR query points must be inside the RGB crop.")
        self._load()
        scale = np.asarray([SOURCE_SIZE / shape[1], SOURCE_SIZE / shape[0]], dtype=np.float32)
        coords = np.column_stack((np.zeros(len(points), dtype=np.float32), (points * scale)[:, ::-1]))
        torch = self._torch
        with torch.inference_mode():
            query = torch.from_numpy(coords).to("mps")[None]
            video = self._video(rgb)
            grids = self._model.get_feature_grids(video, is_training=False)
            queries = self._model.get_query_features(
                video, is_training=False, query_points=query, feature_grids=grids
            )
            initial = self._model.construct_initial_causal_state(len(points), len(queries.resolutions) - 1)
            self._context = [{key: value.to("mps") for key, value in layer.items()} for layer in initial]
        self._queries = queries
        self._shape = shape
        self._scale = scale
        self.step(rgb)

    def step(self, rgb):
        """Return same-frame native x,y predictions and visibility scores."""
        if self._queries is None or self._image_shape(rgb) != self._shape:
            raise ValueError("Reset BootsTAPIR with known points in a fixed crop first.")
        torch = self._torch
        with torch.inference_mode():
            video = self._video(rgb)
            grids = self._model.get_feature_grids(video, is_training=False)
            predictions = self._model.estimate_trajectories(
                video.shape[-3:-1],
                is_training=False,
                feature_grids=grids,
                query_features=self._queries,
                query_points_in_video=None,
                query_chunk_size=64,
                causal_context=self._context,
                get_causal_context=True,
            )
            points = predictions["tracks"][-1][0, :, 0].float().cpu().numpy() / self._scale
            visibility = (
                torch.sigmoid(-predictions["occlusion"][-1])
                * torch.sigmoid(-predictions["expected_dist"][-1])
            )[0, :, 0].float().cpu().numpy()
        self._context = predictions["causal_context"]
        visibility[~np.isfinite(points).all(axis=1) | ~np.isfinite(visibility)] = 0
        return points, visibility
