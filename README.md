# Stereo-Vision 6-DoF Pose Estimation of a Rubik's Cube

![C++](https://img.shields.io/badge/C%2B%2B17-OpenCV%20I%2FO%20only-blue)
![Sensor](https://img.shields.io/badge/Sensor-Intel%20RealSense%20IR%20stereo-lightgrey)

Course project for **Image Analysis with Microcomputer** at the Technical University of Denmark (DTU), fall 2026.

The full 6-DoF pose (rotation and position) of a Rubik's cube is estimated from **one rectified IR stereo pair** of an Intel RealSense D455. The cube is the test object for the project's CubeSat pipeline: it has the same box shape, but a simple, known geometry and many high-contrast corners. **All algorithms are implemented by hand in C++**; OpenCV is used only to load, display and draw images (and for one 3×3 SVD). The CubeSat pipeline is in a separate repository: [btusor/stereo-vision-6dof-cubesat-pose-estimation](https://github.com/btusor/stereo-vision-6dof-cubesat-pose-estimation).

[![Face identification result](media/rubik_face_id_015.png)](media/rubik_face_id_015.png)

## Pipeline

1. **Input:** a rectified $1280\times800$ IR stereo pair; factory intrinsics, $f = 650.47$ px, $B = 95.05$ mm, no calibration.
2. **Corner detection:** Shi–Tomasi score $\lambda_{\min}$ of the structure tensor (Sobel gradients, $5\times5$ window), relative threshold $q = 0.01$, non-maximum suppression, minimum distance 6 px. Harris is implemented as a comparison.
3. **Stereo correspondence:** search along the same image row, $15\times15$ **ZNCC** over $d = 20\dots450$ px; a match needs ZNCC $\ge 0.8$, a unique peak (margin 0.05) and a left–right check within 1 px; sub-pixel disparity from a parabola fit.
4. **Triangulation:** $Z = fB/d$, back-projection through the left camera.
5. **Object isolation:** **DBSCAN** ($\varepsilon = 35$ mm, minPts 4), started from the nearest point; the first cluster is the cube.
6. **Plane fitting:** sequential **RANSAC** (2.5 mm inlier distance, 2000 iterations), candidates must be roughly perpendicular to the faces already found; least-squares refit by SVD.
7. **Cube fit:** initial rotation = nearest rotation to the face normals; **Levenberg–Marquardt** with Huber weights fits an ideal 57 mm cube to all points (point-to-face distance), alternating with re-assignment of the points to the faces. With two visible faces the center is kept fixed along the unseen axis.
8. **Face identification:** a cube fits its box in 24 ways. The visible stickers are projected into the image, their median IR brightness is compared with the expected brightness class (W/Y bright, R/O medium, G/B dark) of every orientation by a **per-face normalized correlation**, and the best one gives $\mathbf{R} = \mathbf{R}_0\mathbf{G}^*$. A result is valid only if it beats the runner-up by 0.2.

**Input pair**

[![Input stereo pair](media/stereo_pair_rubiks_test.png)](media/stereo_pair_rubiks_test.png)

**Stereo matches**

[![Stereo matches](media/step2_matches.png)](media/step2_matches.png)

**Fitted faces and pose**

[![Fitted faces and pose](media/rubik_pose.png)](media/rubik_pose.png)

## Results

On the test pair (015):

- **89** Shi–Tomasi corners (86 on the cube) → **59** stereo matches (median ZNCC 0.933) → **55** cube points after DBSCAN.
- Three faces found, **88.5–89.7°** apart, plane RMS 0.34–0.93 mm.
- Cube fit: RMS **0.64 mm**, all 55 points within 2 mm; center $\mathbf{T} = (72.9,\ 30.2,\ 252.6)$ mm.
- Face identification: best orientation **0.94**, second best 0.34.

**Rotation test** (pairs 031–035): the cube was turned in 10° steps on a printed footprint sheet, with the camera fixed.

| Captures | Estimated | Error | Center shift |
|:---|---:|---:|---:|
| 0° → 10° | 11.87° | +1.87° | 1.1 mm |
| 10° → 20° | 9.61° | −0.39° | 0.8 mm |
| 20° → 30° | 10.47° | +0.47° | 0.4 mm |
| 30° → 40° | 9.50° | −0.50° | 0.6 mm |
| **0° → 40°** | **40.91°** | **+0.91°** | **1.2 mm** |

| 0° | 10° | 20° | 30° | 40° |
|:---:|:---:|:---:|:---:|:---:|
| [![](media/rubik_face_id_031.png)](media/rubik_face_id_031.png) | [![](media/rubik_face_id_032.png)](media/rubik_face_id_032.png) | [![](media/rubik_face_id_033.png)](media/rubik_face_id_033.png) | [![](media/rubik_face_id_034.png)](media/rubik_face_id_034.png) | [![](media/rubik_face_id_035.png)](media/rubik_face_id_035.png) |

## Repository structure

| Path | Contents |
|:---|:---|
| [`project_pose_estimation.cpp`](project_pose_estimation.cpp) | `main()`: runs the report functions on the images in `data/` |
| [`src/config/`](src/config) | all parameters and the camera intrinsics (`Config.hpp`) |
| [`src/core/`](src/core) | shared types (`Corner`, `StereoMatch`, `CubePose`, …) |
| [`src/features/`](src/features) | Sobel/box filters, Shi–Tomasi and Harris detectors |
| [`src/stereo/`](src/stereo) | ZNCC row search with the uniqueness and left–right checks |
| [`src/reconstruction/`](src/reconstruction) | triangulation, DBSCAN, sequential RANSAC plane fitting |
| [`src/pose/`](src/pose) | cube fit with Levenberg–Marquardt (`CubePose`), face identification (`FaceId`) |
| [`src/report/`](src/report) | one function per pipeline step that writes the report figures and a `*_values.txt` with every number |
| [`data/`](data) | test pair 015, rotation series 031–035, sticker model `rubik_model.json` |
| [`media/`](media) | figures used in this README and in the report |

## Usage

Built with Visual Studio 2022 (toolset v143, C++17) against OpenCV 5.0, expected at `C:\opencv\build` (`opencv_world500d.lib`, x64 Debug). The OpenCV `bin` folder must be on the `PATH`, and the working directory must be the project folder so that `data/` is found.

```cpp
// project_pose_estimation.cpp
pe::Config cfg;                                                   // parameters from src/config/Config.hpp

pe::report::writeFeatureDetectionReport("data", "results/report");      // steps 1-2, Shi-Tomasi vs Harris
pe::report::writeStereoCorrespondenceReport("data", "results/report");  // step 3
pe::report::writeTriangulationReport("data", "results/report");         // steps 4-5
pe::report::writePlaneFittingReport("data", "results/report");          // step 6
pe::report::writePoseEstimationReport("data", "results/report");        // step 7
pe::report::writeFaceIdReport("data", "results/report", cfg, "015.png"); // step 8, one pair
pe::report::writePoseSequenceReport("data", "results/report", 31, 35);   // rotation test
```

Each function prints its numbers to the console and writes its figures and a `*_values.txt` to `results/report/` (not tracked by git).
