# Vendored robot model

From the participant pack `ref/reality-check-contestants/engine/rc_engine` (`PUBLISHED_FROM` f864e36):

- `embodiment.py`: copied; `from .cell import WRIST_FOVY` and `from .schema import NUM_JOINTS` replaced by
  the constants 61.1 and 6.
- `assets/ur12e`, `assets/robotiq_2f140`, `assets/wrist_mount`: copied with their LICENSE and VENDORED.md
  files (Universal Robots ROS 2 Description, Robotiq/PickNik descriptions, the team bracket).
