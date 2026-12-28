"""Joint command rate limits for the RLT robot client.

The policy and the chunk queue may replan at different times. Limit the actual
joint targets sent to ROS, including the 200 Hz interpolation points, so a new
chunk cannot reverse a joint's commanded velocity in one publication.
"""

import numpy as np


class JointMotionLimiter:
    def __init__(
        self,
        joint_count: int,
        *,
        max_speed: float,
        max_acceleration: float,
        position_deadband: float = 0.0,
    ) -> None:
        if joint_count <= 0 or not np.isfinite(max_speed) or max_speed <= 0:
            raise ValueError("joint_count and max_speed must be positive")
        if not np.isfinite(max_acceleration) or max_acceleration <= 0:
            raise ValueError("max_acceleration must be positive")
        if not np.isfinite(position_deadband) or position_deadband < 0:
            raise ValueError("position_deadband must be nonnegative")
        self._joint_count = joint_count
        self.max_speed = float(max_speed)
        self.max_acceleration = float(max_acceleration)
        self.position_deadband = float(position_deadband)
        self.lower = self.upper = None
        self.reset()

    def set_position_limits(self, lower, upper) -> None:
        self.lower, self.upper = self._vector(lower), self._vector(upper)
        if np.any(self.lower >= self.upper):
            raise ValueError("Every joint lower bound must be below its upper bound")
        self.reset(self.position, now=self.time)

    def reset(self, position=None, *, now: float | None = None) -> None:
        self.position = None if position is None else self._vector(position)
        if self.position is not None and self.lower is not None:
            self.position = np.clip(self.position, self.lower, self.upper)
        self.velocity = np.zeros(self._joint_count, dtype=np.float64)
        self.time = now

    def hold(self, position, *, now: float) -> None:
        """A paused controller has stopped moving; restart from zero velocity."""
        self.reset(position, now=now)

    def step(self, target, *, now: float, position_deadband: float | None = None) -> np.ndarray:
        deadband = self.position_deadband if position_deadband is None else float(position_deadband)
        if not np.isfinite(deadband) or deadband < 0:
            raise ValueError("position_deadband must be finite and nonnegative")
        goal = self._vector(target)
        if self.lower is not None:
            goal = np.clip(goal, self.lower, self.upper)
        if self.position is None:
            self.reset(goal, now=now)
            return goal.copy()

        elapsed = 0.0 if self.time is None else max(0.0, now - self.time)
        if elapsed > 0.03:
            # More than six 200 Hz ticks without a command means the robot has
            # been holding the last target, so restart from zero velocity.
            self.velocity[:] = 0.0
        # Never turn a long inference stall into one large commanded jump. Normal
        # interpolation points are about 5 ms apart; 20 ms tolerates timer jitter.
        dt = min(elapsed, 0.02)
        if dt <= 0.0:
            return self.position.copy()

        error = goal - self.position
        # Do not chase a goal that flickers by only a few milliradians around the
        # current target. Subtracting the deadband from the braking distance lets
        # a sustained larger correction retain its full speed and direction.
        remaining = np.maximum(np.abs(error) - deadband, 0.0)
        braking_speed = np.sqrt(2.0 * self.max_acceleration * remaining)
        desired_velocity = np.sign(error) * np.minimum.reduce(
            (remaining / dt, braking_speed, np.full(self._joint_count, self.max_speed))
        )
        if self.lower is not None:
            # Reserve stopping distance before the hard bound. With q_next=q+v*dt,
            # require v*dt+v**2/(2*a) <= distance, so the next ticks can brake
            # without a final per-joint position clamp that would violate acceleration.
            a_dt = self.max_acceleration * dt
            upper_speed = (
                np.sqrt(a_dt * a_dt + 2 * self.max_acceleration * np.maximum(self.upper - self.position, 0))
                - a_dt
            )
            lower_speed = (
                np.sqrt(a_dt * a_dt + 2 * self.max_acceleration * np.maximum(self.position - self.lower, 0))
                - a_dt
            )
            desired_velocity = np.clip(desired_velocity, -lower_speed, upper_speed)
        velocity = np.clip(
            desired_velocity,
            self.velocity - self.max_acceleration * dt,
            self.velocity + self.max_acceleration * dt,
        )
        velocity = np.clip(velocity, -self.max_speed, self.max_speed)
        self.position = self.position + velocity * dt
        self.velocity = velocity
        self.time = now
        return self.position.copy()

    def _vector(self, values) -> np.ndarray:
        vector = np.asarray(values, dtype=np.float64).reshape(-1)
        if vector.shape != (self._joint_count,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"expected {self._joint_count} finite joint positions")
        return vector.copy()
