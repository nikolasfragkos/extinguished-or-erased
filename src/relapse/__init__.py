"""Tests of relapse after the removal of trained behaviour in pixel-maze PPO agents."""

import os

# Set before any module imports pygame, so nothing opens a window or prints a banner
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
