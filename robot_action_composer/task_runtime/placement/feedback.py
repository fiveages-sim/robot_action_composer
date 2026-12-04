"""Bounded, axis-independent insertion progress based on measured object poses."""

import math


class InsertionFeedbackError(RuntimeError):
    """Measured task error; distinct from unavailable feedback or control faults."""


def damped_correction(correction, planned_step, gain):
    """Scale measured residual, without slowing the planned insertion distance."""
    if not math.isfinite(gain) or not 0 < gain <= 1:
        raise ValueError("feedback_gain must be in (0, 1]")
    return tuple(step + gain * (delta - step)
                 for delta, step in zip(correction, planned_step))


class InsertionProgress:
    def __init__(self, rim, direction, approach, depth, *, step=0.01,
                 lateral_tolerance=0.002, axial_tolerance=0.003,
                 tilt_tolerance_deg=3.0, max_correction=0.03,
                 max_contact_correction=0.005, max_attempts=5, max_tilt_deg=15.0):
        values = (*rim, *direction, approach, depth, step, lateral_tolerance,
                  axial_tolerance, tilt_tolerance_deg, max_correction, max_contact_correction, max_tilt_deg)
        if not all(math.isfinite(float(x)) for x in values):
            raise ValueError("Insertion feedback parameters must be finite")
        if min(approach, depth, step, lateral_tolerance, axial_tolerance,
               tilt_tolerance_deg, max_correction, max_contact_correction, max_tilt_deg) <= 0:
            raise ValueError("Insertion feedback distances/tolerances must be positive")
        if not 1 <= max_attempts <= 5 or int(max_attempts) != max_attempts:
            raise ValueError("feedback_max_attempts must be an integer in [1, 5]")
        norm = math.sqrt(sum(x*x for x in direction))
        if norm < 1e-9:
            raise ValueError("Insertion direction must be nonzero")
        self.direction = tuple(x/norm for x in direction)
        count = math.ceil((approach+depth)/step)
        if count > 20:
            raise ValueError("Insertion feedback supports at most 20 descent segments")
        self.offsets = [-approach + (approach+depth)*i/count for i in range(count+1)]
        self.rim = rim
        self.lateral_tolerance = lateral_tolerance
        self.axial_tolerance = axial_tolerance
        self.tilt_tolerance_deg = tilt_tolerance_deg
        self.max_correction = max_correction
        self.max_contact_correction = max_contact_correction
        self.max_tilt_deg = max_tilt_deg
        self.max_attempts = max_attempts
        self.index = 0
        self.attempts = 0
        self.last_errors = (0.0, 0.0)

    def point(self):
        return tuple(p+d*self.offsets[self.index] for p, d in zip(self.rim, self.direction))

    def observe(self, bottom, tilt_deg):
        """Return the next bottom goal, or None only after final seating is measured.

        Large errors never trigger blind descent/release. Once inside the hole,
        the lateral correction limit is reduced to avoid dragging through its wall.
        """
        if not all(math.isfinite(float(x)) for x in (*bottom, tilt_deg)):
            raise RuntimeError("Insertion feedback is nonfinite")
        delta = tuple(p-b for p, b in zip(self.point(), bottom))
        axial = sum(x*d for x, d in zip(delta, self.direction))
        lateral = math.sqrt(sum((x-axial*d)**2 for x, d in zip(delta, self.direction)))
        self.last_errors = (lateral, axial)
        measured_depth = sum((b-r)*d for b, r, d in zip(bottom, self.rim, self.direction))
        limit = self.max_contact_correction if measured_depth >= 0 else self.max_correction
        if lateral > limit or abs(axial) > self.max_correction or tilt_deg > self.max_tilt_deg:
            raise InsertionFeedbackError(f"Insertion feedback outside correction envelope: lateral={lateral:.4f}m "
                               f"axial={axial:.4f}m tilt={tilt_deg:.2f}deg; gripper remains closed")
        arrived = (lateral <= self.lateral_tolerance and abs(axial) <= self.axial_tolerance
                   and tilt_deg <= self.tilt_tolerance_deg)
        if arrived:
            if self.index == len(self.offsets)-1:
                return None
            self.index += 1
            self.attempts = 0
        if self.attempts >= self.max_attempts:
            raise InsertionFeedbackError(f"Insertion feedback did not converge at segment {self.index}: "
                               f"lateral={lateral:.4f}m axial={axial:.4f}m tilt={tilt_deg:.2f}deg; "
                               "no descent/release")
        self.attempts += 1
        return self.point()
