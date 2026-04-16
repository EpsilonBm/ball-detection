"""Multi-object tracker pipeline orchestrator."""

from __future__ import annotations

from mot_tracker.core.data_assoc import associate_detections_to_tracks
from mot_tracker.core.types import Detection

from .track import Track


class MultiObjectTracker:
    """Prediction-association-update loop for multiple objects."""

    def __init__(
        self,
        max_coast_frames: int = 30,
        min_confirmed_hits: int = 2,
        max_mahalanobis_sq: float = 9.48,
    ) -> None:
        self.max_coast_frames = max_coast_frames
        self.min_confirmed_hits = min_confirmed_hits
        self.max_mahalanobis_sq = max_mahalanobis_sq

        self._tracks: list[Track] = []
        self._next_track_id = 1

    @property
    def tracks(self) -> list[Track]:
        return self._tracks

    def _spawn_track(self, detection: Detection) -> None:
        track = Track.from_detection(track_id=self._next_track_id, detection=detection)
        self._tracks.append(track)
        self._next_track_id += 1

    def step(self, detections: list[Detection], dt: float = 1.0) -> list[Track]:
        """Run one full MOT step and return active tracks."""
        for track in self._tracks:
            track.predict(dt=dt)

        snapshots = [t.snapshot() for t in self._tracks]
        matches, unmatched_track_idx, unmatched_det_idx = associate_detections_to_tracks(
            tracks=snapshots,
            detections=detections,
            max_mahalanobis_sq=self.max_mahalanobis_sq,
        )

        for ti, di in matches:
            self._tracks[ti].update(detections[di])

        for di in unmatched_det_idx:
            self._spawn_track(detections[di])

        # Unmatched tracks are coasted by predict(). Remove stale tracks.
        self._tracks = [
            t
            for i, t in enumerate(self._tracks)
            if (i not in unmatched_track_idx) or (t.time_since_update <= self.max_coast_frames)
        ]

        return self.get_confirmed_tracks()

    def get_confirmed_tracks(self) -> list[Track]:
        return [
            t
            for t in self._tracks
            if t.hits >= self.min_confirmed_hits or t.time_since_update == 0
        ]
