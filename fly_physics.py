"""Fly rigid-body kinematics: motor-neuron activation -> forces/torques -> pose.
Also owns the simple landed/flying state machine so eating/drinking (handled
by main.py against World's food/water entries) only happens while grounded."""
import numpy as np

ARENA_HALF = 6.0
GROUND_Y = 0.05
GRAVITY = -1.2
LANDING_HEIGHT_MARGIN = 0.25
LANDING_MAX_SPEED = 0.45
TAKEOFF_THRUST = 0.22


class FlyBody:
    def __init__(self, position=(0.0, 1.0, 0.0)):
        self.position = np.array(position, dtype=np.float64)
        self.velocity = np.zeros(3, dtype=np.float64)
        self.yaw = 0.0
        self.wingbeat_phase = 0.0
        self.wingbeat_freq = 0.0
        self._escape_cooldown = 0.0
        self.landed = False
        self.eating = False

    def forward_vector(self):
        return np.array([np.sin(self.yaw), 0.0, np.cos(self.yaw)])

    def apply_motor_output(self, left_wing, right_wing, leg_drive, giant_fiber, wind, dt, nearby_target=None):
        thrust = (left_wing + right_wing) * 0.5
        yaw_torque = (right_wing - left_wing) * 3.0

        if self.landed:
            self.eating = nearby_target is not None
            if giant_fiber > 0.5 or thrust > TAKEOFF_THRUST:
                self.landed = False
                self.eating = False
            else:
                self.wingbeat_freq = 0.0
                self.velocity *= 0.3
                self.yaw += yaw_torque * dt * 0.2
                return

        self.yaw += yaw_torque * dt
        self.wingbeat_freq = 20.0 + thrust * 180.0
        self.wingbeat_phase += self.wingbeat_freq * dt * 2.0 * np.pi

        forward = self.forward_vector()
        lift = max(0.0, thrust - 0.15) * 6.0
        walk = leg_drive * 0.8 if thrust < 0.1 else 0.0

        accel = forward * (thrust * 4.0 + walk) + np.array([0.0, lift, 0.0])
        if thrust < 0.15:
            accel[1] += GRAVITY
        accel += wind * 1.5

        if giant_fiber > 0.55 and self._escape_cooldown <= 0.0:
            accel += -forward * 3.0 + np.array([0.0, 8.0, 0.0])
            self._escape_cooldown = 0.5
        self._escape_cooldown = max(0.0, self._escape_cooldown - dt)

        self.velocity += accel * dt
        self.velocity *= 0.88
        self.position += self.velocity * dt

        self.position[1] = max(GROUND_Y, min(self.position[1], ARENA_HALF * 1.5))
        self.position[0] = float(np.clip(self.position[0], -ARENA_HALF, ARENA_HALF))
        self.position[2] = float(np.clip(self.position[2], -ARENA_HALF, ARENA_HALF))

        speed = float(np.linalg.norm(self.velocity))
        near_ground = self.position[1] <= GROUND_Y + LANDING_HEIGHT_MARGIN
        near_target = nearby_target is not None
        if thrust < 0.12 and speed < LANDING_MAX_SPEED and giant_fiber < 0.3 and (near_ground or near_target):
            self.landed = True
            self.velocity[:] = 0.0
            if near_target:
                self.position = np.array(nearby_target, dtype=np.float64)
                self.position[1] = max(GROUND_Y, self.position[1]) + 0.03
            else:
                self.position[1] = GROUND_Y
        elif self.position[1] <= GROUND_Y:
            self.velocity[1] = max(0.0, self.velocity[1])

    def swat(self, impulse):
        self.velocity += impulse
        self.landed = False
        self._escape_cooldown = 0.0
