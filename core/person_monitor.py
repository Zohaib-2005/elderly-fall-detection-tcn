"""Per-person fall monitoring for several people in one camera view.

PersonMonitor tracks every skeleton MediaPipe returns (PersonTracker) and
gives each ID its own RealtimeFeatureCalculator and FallDetector, so one
person's movement never mixes into another person's features. A person who
is briefly not detected keeps their state until the tracker drops them
(TRACK_MAX_LOST_S), so they still count as "down" while hidden.

After a short detection gap only the per-frame velocity restarts; the hip
history is kept, so someone lost mid-fall who comes back lying lower still
shows a hip_drop and is detected as a fall (live run 2026-11-27).
"""

from dataclasses import dataclass
from pathlib import Path

from core.landmark_quality import assess_pose, landmark_state
from core.features import RealtimeFeatureCalculator
from core.fall_detector import FallDetector, FallState
from core.ml_fall_detector import DEFAULT_ONNX_PATH, ML_TUNED_PRESETS, MLFallDetector
from core.ml_features import extract_ml_frame_features
from core.person_tracker import (
    PersonTracker, skeleton_box, suppress_duplicates,
)

DOWN_STATES = (FallState.FALLING, FallState.FALLEN)


@dataclass
class PersonResult:
    track_id: int
    landmarks: list
    states: list
    assessment: dict
    box: tuple
    features: dict
    state: FallState
    confidence: float
    reason: str
    fallen_duration: float
    entered_falling: bool
    standing: bool  # this frame: torso upright and legs under the hips
    label: int      # number shown to people (P1, P2, ...); track_id stays internal


# Velocity is measured per frame, so after a detection gap longer than this the
# next frame's position change would look like a one-frame drop: restart it.
# (hip_drop is time-based and deliberately keeps its history across the gap.)
GAP_RESET_S = 0.25


class _Person:
    __slots__ = ("calculator", "detector", "last_state", "last_seen", "prev_hip_y", "last_confirmed")

    def __init__(self, sensitivity, detector_type="ml", model_path=DEFAULT_ONNX_PATH,
                 detector_factory=None, ml_options=None):
        self.calculator = RealtimeFeatureCalculator()
        if detector_factory is not None:
            self.detector = detector_factory(sensitivity)
        elif detector_type == "rule":
            self.detector = FallDetector()
            self.detector.tune_sensitivity(sensitivity)
        elif detector_type == "ml":
            self.detector = MLFallDetector(model_path=model_path, sensitivity=sensitivity,
                                           **dict(ML_TUNED_PRESETS[sensitivity], **(ml_options or {})))
        else:
            raise ValueError(f"Unknown detector_type: {detector_type!r}")
        self.last_state = FallState.NORMAL
        self.last_seen = None
        self.prev_hip_y = None
        self.last_confirmed = None  # time the person detector last confirmed this track


# A track confirmed by the person detector stays confirmed this long. Requiring a confirmation on every
# frame cost 10 of 19 caught own falls (the detector often misses people mid-fall or lying down).
PERSON_CONFIRM_MEMORY_S = 10.0


class PersonMonitor:
    def __init__(self, tracker=None, sensitivity: str = "medium",
                 detector_type: str = "ml", model_path: Path | str = DEFAULT_ONNX_PATH,
                 detector_factory=None, ml_options: dict | None = None, person_detector=None):
        """ml_options: extra MLFallDetector settings (e.g. person_gate=True, long_lie_s=30).
        person_detector: optional core.person_validity.PersonDetectorGate; the caller runs its
        update(mp_image, w, h) each frame, and each skeleton is then checked against its person boxes."""
        self.tracker = tracker or PersonTracker()
        self.sensitivity = sensitivity
        self.model_path = Path(model_path)
        if detector_type == "ml" and detector_factory is None and not self.model_path.exists():
            # Keep the camera loop usable before a model has been trained/exported.
            print(f"[PersonMonitor] {self.model_path} not found; using the rule-based detector. "
                  "Run scripts/train_models.py to create it.")
            detector_type = "rule"
        self.detector_type = detector_type
        self.detector_factory = detector_factory
        self.ml_options = dict(ml_options or {})
        self.person_detector = person_detector
        self._people = {}

    @property
    def active_count(self):
        return len(self._people)

    def people_down(self):
        """IDs whose last state is FALLING/FALLEN, including briefly hidden people."""
        return sorted(tid for tid, p in self._people.items() if p.last_state in DOWN_STATES)

    def labels(self):
        """{track_id: shown number} of every tracked person."""
        return self.tracker.shown_numbers()

    def down_labels(self):
        """Shown numbers of people_down(), sorted."""
        labels = self.labels()
        return sorted(labels[tid] for tid in self.people_down() if tid in labels)

    def states(self):
        """{track_id: last FallState} of every tracked person, including briefly hidden ones."""
        return {tid: p.last_state for tid, p in self._people.items()}

    def update(self, poses, capture_ms, width, height):
        """Process one frame's skeletons; returns one PersonResult per pose, same order."""
        poses = list(poses or [])
        now_s = capture_ms / 1000.0
        boxes = [skeleton_box(lms) for lms in poses]
        visibility = [
            sum((getattr(p, "visibility", 0.0) or 0.0) for p in lms) / max(len(lms), 1)
            for lms in poses
        ]
        boxes = suppress_duplicates(boxes, visibility)  # same body twice -> keep one
        ids = self.tracker.update(boxes, now_s, hold_ids=self.people_down())

        for tid in self.tracker.dropped:
            self._people.pop(tid, None)

        labels = self.tracker.shown_numbers()
        results = []
        for landmarks, box, tid in zip(poses, boxes, ids):
            if tid is None:
                continue
            person = self._people.get(tid)
            if person is None:
                person = self._people[tid] = _Person(
                    self.sensitivity,
                    detector_type=self.detector_type,
                    model_path=self.model_path,
                    detector_factory=self.detector_factory,
                    ml_options=self.ml_options,
                )

            dt = None
            if person.last_seen is not None:
                dt = now_s - person.last_seen
                if dt > GAP_RESET_S:
                    person.calculator.reset_velocity()
                    person.prev_hip_y = None
                    dt = None
            person.last_seen = now_s

            states = [landmark_state(p) for p in landmarks]
            assessment = assess_pose(landmarks, states)
            features = person.calculator.calculate_features(
                landmarks, states, capture_ms, width, height
            )
            ml_vec, cur_hip = extract_ml_frame_features(
                landmarks, states, features, width, height,
                prev_hip_y=person.prev_hip_y, dt=dt,
            )
            person.prev_hip_y = cur_hip

            det_kwargs = dict(
                body_angle=features["body_angle"],
                vertical_velocity=features["vertical_velocity"],
                body_aspect_ratio=features["body_aspect_ratio"],
                landmark_quality=features["landmark_quality"],
                timestamp=now_s,
                hip_drop=features["hip_drop"],
                hips_above_feet=features["hips_above_feet"],
            )
            if isinstance(person.detector, MLFallDetector):
                det_kwargs["ml_vec"] = ml_vec
                if self.person_detector is not None and box is not None:
                    if self.person_detector.confirms(box):
                        person.last_confirmed = now_s
                    det_kwargs["person_confirmed"] = (
                        person.last_confirmed is not None
                        and now_s - person.last_confirmed <= PERSON_CONFIRM_MEMORY_S)
            _, confidence, reason = person.detector.process_frame(**det_kwargs)
            # Use the detector's internal state: on a low-quality frame process_frame
            # reports NORMAL while the fall is still in progress (would re-fire alerts).
            state = person.detector.current_state
            entered = state == FallState.FALLING and person.last_state != FallState.FALLING
            person.last_state = state
            det = person.detector
            angle, legs = features["body_angle"], features["hips_above_feet"]
            standing = (angle is not None and angle < det.exit_angle_threshold
                        and legs is not None and det.legs_under_threshold is not None
                        and legs >= det.legs_under_threshold)

            results.append(PersonResult(
                track_id=tid, landmarks=landmarks, states=states, assessment=assessment,
                box=box, features=features, state=state, confidence=confidence,
                reason=reason, fallen_duration=person.detector.fallen_duration,
                entered_falling=entered, standing=standing, label=labels[tid],
            ))
        return results
