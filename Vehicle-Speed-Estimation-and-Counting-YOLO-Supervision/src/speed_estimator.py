"""
SpeedEstimator
--------------
Tracks each vehicle's real-world (bird's-eye) position over time using the
ViewTransformer, then computes speed in km/h from the distance travelled
over a rolling time window.

Drop this in as: src/speed_estimator.py
(Replace your existing SpeedEstimator class with this one, and make sure
src/__init__.py exports it, e.g.:  from .speed_estimator import SpeedEstimator)
"""

from collections import defaultdict, deque

import numpy as np
import supervision as sv


class SpeedEstimator:
    def __init__(self, fps: float, view_transformer, history_seconds: float = 1.0):
        """
        fps: video frame rate (frames per second)
        view_transformer: object with a `.transform_points(points: np.ndarray) -> np.ndarray`
                           method that maps image-space points to real-world (meter) space
        history_seconds: how many seconds of history to keep per tracked object.
                          Speed is computed using up to this many seconds of movement.
        """
        self.fps = fps
        self.view_transformer = view_transformer
        self.history_len = max(int(fps * history_seconds), 2)

        # tracker_id -> deque of (x, y) points in real-world meters
        self.coordinates: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=self.history_len)
        )

    def update(self, detections: sv.Detections) -> sv.Detections:
        """
        Updates internal history with the current frame's detections and
        attaches a 'speed' (km/h, float, 0 if not yet computable) array to
        detections.data.
        """
        speeds = np.zeros(len(detections), dtype=float)

        if len(detections) == 0 or detections.tracker_id is None:
            detections.data["speed"] = speeds
            return detections

        # Use bottom-center of each box as the vehicle's ground-contact point.
        anchor_points = detections.get_anchors_coordinates(
            anchor=sv.Position.BOTTOM_CENTER
        )

        # Transform image-space points into real-world (meter) space.
        transformed_points = self.view_transformer.transform_points(
            points=anchor_points
        ).astype(np.float64)

        for i, tracker_id in enumerate(detections.tracker_id):
            point = transformed_points[i]
            self.coordinates[tracker_id].append(point)

            history = self.coordinates[tracker_id]

            # Need at least a few points before we trust a speed estimate.
            if len(history) < max(self.history_len // 2, 2):
                speeds[i] = 0.0
                continue

            start = history[0]
            end = history[-1]

            distance_m = float(np.linalg.norm(end - start))
            time_s = len(history) / self.fps

            if time_s <= 0:
                speeds[i] = 0.0
                continue

            speed_mps = distance_m / time_s
            speed_kmh = speed_mps * 3.6

            speeds[i] = round(speed_kmh, 1)

        detections.data["speed"] = speeds
        return detections