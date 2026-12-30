# CLAUDE.md

Replication notes for `direct_visual_lidar_calibration` (Koide et al., ICRA 2023): target-less LiDAR-camera extrinsic calibration.

## Pipeline (C++, ROS 1/ROS 2)
- `preprocess` (`src/preprocess_ros2.cpp`, `src/vlcal/preprocess/`): bags -> dense cloud (`.ply`), image, LiDAR intensity/index images, `calib.json`. `-a` picks topics, `-d` is for spinning LiDARs.
- Initial guess: `initial_guess_manual` (GUI) or `scripts/find_matches_superglue.py` + `initial_guess_auto` (RANSAC; reads `<bag>_matches.json`).
- `calibrate` (`src/calibrate.cpp`, `src/vlcal/calib/visual_camera_calibration.cpp`): hidden-point removal + NID minimisation (BFGS or Nelder-Mead). `--background --auto_quit` runs without interaction but still needs an OpenGL display (Xvfb is enough).
- `viewer`: inspection GUI. `calib.json`: `T_lidar_camera = [x y z qx qy qz qw]`, camera frame to LiDAR frame.

## Replication Docker files (upstream's are in docker/{noetic,humble,jazzy})
- `docker/demo_headless/`: the demo that works from a clone (five Livox bags, `get_data.sh` downloads them).
- `docker/Dockerfile.demo` (first demo; needs a `.ply` of 13 MB that is not in the branch): upstream image + Xvfb + demo. Build and run commands are in its header.
- `docker/run_demo.sh`: one Livox bag, two starts, compared with the published `calib.json` in `docs/example.md`; prints `[demo] RESULT: PASS|FAIL`.
- `docker/evaluate.py`: independent numpy scores (NID, depth edges on image gradient), pose distances, overlays.
- `docker/sift_matches.py`: SIFT stand-in for SuperGlue (not the paper's matcher).
- `docker/criterion.txt`: pass criterion. `docker/demo_data/`: CC BY 4.0, see its `ATTRIBUTION.txt`.
- SuperGlue is non-commercial research only: never add it to the image or this repository.
