# project_pose_estimation (C++)

Stereo-vision 6-DoF pose estimation of a CubeSat model.

## Layout

```
project_pose_estimation.cpp   main: load images, run the steps, show and save results
src/
  core/        Types.hpp       data passed between steps (Corner, StereoMatch, MatchStats)
  config/      Config.hpp      every tunable parameter, one struct per step
  features/    Filters         filter2d (Sobel, box sum), maxFilter
               ShiTomasi       Step 1: gradients, structure tensor, min eigenvalue, pickCorners
  stereo/      StereoMatcher   Step 2: ZNCC row search, uniqueness, sub-pixel, left-right check
data/          input images (cube_L.png, cube_R.png)
results/       created at run time
```

## What OpenCV is used for (and what not)

- **Used:** `cv::Mat` as the image container (like a NumPy array), element-wise
  maths (`+`, `*`, `.mul()`, `cv::max`, `cv::abs`), padding (`copyMakeBorder`,
  like `np.pad`), `imread` / `imwrite` / `imshow`, `cvtColor`, drawing
  (`line`, `circle`, `applyColorMap`).
- **Not used:** the algorithms themselves. `filter2d`, Sobel gradients, the
  structure tensor, the eigenvalue, non-maximum suppression, ZNCC, the
  sub-pixel fit and the left-right check are all written by hand in `src/`.
  (Not `cv::filter2D`, `cv::Sobel`, `cv::dilate`, `cv::cornerMinEigenVal`,
  `cv::goodFeaturesToTrack`, `cv::matchTemplate`, `cv::StereoBM`.)

## Conventions

- Images are single channel `CV_64F` (double). Access: `img.at<double>(y, x)`
  or row pointers `img.ptr<double>(y)[x]` in hot loops.
- Each step: one module = `.hpp` (what it does) + `.cpp` (how), one params
  struct in `Config.hpp`, one output type in `Types.hpp`, one block in `main`.
- Everything is in `namespace pe`.

## Running

Results are saved to `/results`.

## CubeSat pipeline

`pe::runCubeSat("data", "results/cubesat", first, last)` (called from `main`) estimates the
6-DoF pose and the docking vector of the DTU CubeSat for `data/left_NNN.png` + `data/right_NNN.png`,
NNN = first..last. It needs the CAD model `data/DTU_CubeSat.STL` (binary STL).
Port of the Python reference `CubeSat/cubesat_pose.py`, `cubesat_pose_lib.py`, `cubesat_model.py`.

```
src/pose/  CubeSatModel     model from the STL: plate offsets, sharp edges (sampled every mm),
                            surface samples, docking point and normal
           CubeSatPose      steps 5-9, the building blocks: gradient images, 24 orientation hypotheses,
                            occlusion test (z-buffer), CAD edge search in both images, LM refinement
                            on edges + stereo points, precision/recall ranking, covariance, docking frame
           CubeSatPipeline  the driver: steps 1-4 (the Rubik's cube code with the numbers in
                            CubeSatParams) + steps 5-9, overlay image and json per pair
```

Output in `results/cubesat/`: `left_NNN_pose.png` (left | right overlay: CAD edges green, docking
normal red), `left_NNN_pose.json` (same keys as the Python `*_pose.json`) and `cubesat_summary.txt`.
All parameters are in `CubeSatParams` (`src/config/Config.hpp`). Again only `cv::Mat`, image I/O and
drawing come from OpenCV; the STL reader, filters, z-buffer, edge search, Levenberg-Marquardt and
the covariance are written by hand.
