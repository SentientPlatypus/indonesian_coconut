# RLViser episode capture (V2c)

Headless MP4 of an `indococo-episode/v1` JSON, on EC2, **CPU only**:
Xvfb + Mesa lavapipe Vulkan (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`,
`WGPU_BACKEND=vulkan`, `CUDA_VISIBLE_DEVICES=`), ffmpeg x11grab, `nice -n 19`.

Car rotations must be in the RocketSim frame (`meta.rotation = "rocketsim"`).

- **Replay segments:** `unreal_quat_to_rocketsim` in `replay_rotation.py` (Unreal
  left-handed quat, X-flip, then 180° about car up — see that file). Used by
  `/workspace/v3_design/export_episode.py`.
- **Sim episodes:** `TRAJ_DUMP` now appends the sim's forward and up to each
  car; `traj_to_episode.py` turns a dump into episode JSON (quat from the rot
  mat, no Unreal conversion).

`render_episode.py` asserts that on-ground cars at speed > 500 have forward
within a few degrees of velocity (median / p90; sharp powerslides are a tail).
