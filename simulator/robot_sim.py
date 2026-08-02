"""Software robot simulator (no hardware).

A lightweight 7-DoF arm simulator that:
  - holds a current joint state (rad),
  - accepts a predicted action chunk (B, T, 7) and steps through it,
  - renders an overhead + side matplotlib view of the arm as a PIL image.

The first 6 DoF are joint angles; the 7th is a gripper command in [0,1].
Forward kinematics use a simple planar chain so the visualization is purely
illustrative — its job is to show the control loop, not to be physically accurate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class ArmState:
    # 6 joint angles (rad) + 1 gripper [0,1]; initial pose = libero-like home
    joints: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.76, 2.97, -0.22, -0.13, 0.0]))
    # link lengths (px) for visualization
    link_lengths: tuple = (60, 70, 60, 30)

    def to_state_vector(self) -> np.ndarray:
        """Return the 8-d state vector expected by SmolVLA (joints + dummy)."""
        # libero state is 8-d: 6 joints + 2 gripper-related; pad gripper.
        return np.concatenate([self.joints[:6], [self.joints[6], 1.0 - self.joints[6]]])


class RobotSimulator:
    """Steps through action chunks and renders frames."""

    def __init__(self, img_size: int = 256):
        self.state = ArmState()
        self.img_size = img_size
        self.history: list[np.ndarray] = []
        self.step_idx = 0

    def reset(self):
        self.state = ArmState()
        self.history = []
        self.step_idx = 0

    def get_state_vector(self) -> np.ndarray:
        return self.state.to_state_vector()

    def step(self, action: np.ndarray):
        """Apply one 7-DoF action. action[:6] = delta joint targets (rad),
        action[6] = absolute gripper command in [0,1].

        SmolVLA-libero actions are absolute joint targets for DoF 0-5 and a
        gripper command for DoF 6; we treat them as absolute to match the
        libero convention, clipping to safe ranges.
        """
        joints = self.state.joints.copy()
        # Absolute joint targets (libero convention)
        joints[:6] = np.clip(action[:6], -math.pi, math.pi)
        # Gripper: action[6] in libero is roughly [-1,1] → map to [0,1]
        g = float(np.clip((action[6] + 1.0) / 2.0, 0.0, 1.0))
        joints[6] = g
        self.state.joints = joints
        self.history.append(joints.copy())
        self.step_idx += 1

    def execute_chunk(self, action_chunk: np.ndarray, callback=None):
        """Execute a (T, 7) chunk. `callback(frame_img, step_idx)` is called per step."""
        for t in range(action_chunk.shape[0]):
            self.step(action_chunk[t])
            if callback is not None:
                callback(self.render(), self.step_idx)

    # ----------------------------------------------------------------- #
    # Rendering
    # ----------------------------------------------------------------- #
    def render(self) -> Image.Image:
        """Top-down planar render of the arm (first 3 joints)."""
        sz = self.img_size
        img = Image.new("RGB", (sz, sz), (245, 245, 245))
        draw = ImageDraw.Draw(img)
        cx, cy = sz // 2, sz - 20
        # base
        draw.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=(60, 60, 60))
        x, y = float(cx), float(cy)
        angle = -math.pi / 2  # pointing up
        pts = [(x, y)]
        j = self.state.joints
        for i, L in enumerate(self.state.link_lengths):
            if i < len(j):
                angle += float(j[i]) * (1.0 if i % 2 == 0 else -1.0)
            x2 = x + L * math.cos(angle)
            y2 = y + L * math.sin(angle)
            pts.append((x2, y2))
            # link
            draw.line([pts[-2], pts[-1]], fill=(40, 90, 200), width=6)
            draw.ellipse([x2 - 5, y2 - 5, x2 + 5, y2 + 5], fill=(200, 120, 40))
            x, y = x2, y2
        # gripper
        gripper_open = float(j[6]) if len(j) > 6 else 0.5
        g_len = 10 + 18 * gripper_open
        perp = angle + math.pi / 2
        gx1 = x + g_len * math.cos(perp)
        gy1 = y + g_len * math.sin(perp)
        gx2 = x - g_len * math.cos(perp)
        gy2 = y - g_len * math.sin(perp)
        draw.line([(x, y), (gx1, gy1)], fill=(200, 40, 40), width=4)
        draw.line([(x, y), (gx2, gy2)], fill=(200, 40, 40), width=4)
        # HUD
        info = f"step={self.step_idx}  grip={gripper_open:.2f}"
        draw.text((8, 8), info, fill=(0, 0, 0))
        return img

    def render_trajectory(self, max_pts: int = 60) -> Image.Image:
        """Render current arm + recent end-effector trajectory."""
        img = self.render()
        draw = ImageDraw.Draw(img)
        if len(self.history) < 2:
            return img
        # Recompute end-effector positions for history
        sz = self.img_size
        cx, cy = sz // 2, sz - 20
        pts = []
        for j in self.history[-max_pts:]:
            x, y, ang = float(cx), float(cy), -math.pi / 2
            for i, L in enumerate(self.state.link_lengths):
                if i < len(j):
                    ang += float(j[i]) * (1.0 if i % 2 == 0 else -1.0)
                x += L * math.cos(ang)
                y += L * math.sin(ang)
            pts.append((x, y))
        for i in range(1, len(pts)):
            draw.line([pts[i - 1], pts[i]], fill=(40, 180, 40), width=2)
        return img
