#pragma once
// CubeSat pipeline: 6-DoF pose and docking vector of the DTU CubeSat from one IR stereo pair,
// model-based (measured CAD: data/DTU_CubeSat.STL). Python: cubesat_pose.py
//
//   1 Shi-Tomasi corners (left image)                         src/features/ShiTomasi
//   2 ZNCC row matching + left/right check                    src/stereo/StereoMatcher
//   3 triangulation, DBSCAN from the nearest point            Object_isolation
//     + every point within regionRadius of the cluster centre (the plates give few, sparse points)
//   4 sequential RANSAC -> 2-3 roughly perpendicular plates   PlaneFit
//   -- from here on new for the CubeSat (src/pose/CubeSatPose) --
//   5 24 orientation hypotheses: the plates give R up to the axis order; every hypothesis gets its
//     translation from the plates and the CAD plate offsets, LM on point-to-plate distances, and a
//     first score (support of its visible CAD edges by the image gradients)
//   6 the best topK hypotheses are refined on the image edges (coarse-to-fine: blurred gradient
//     images sigma 6 / 3.5 / 2 px, then sharp) and ranked by precision x recall of the FEATURE
//     edges (pocket, holes, chips) in both images
//   7 final refinement of the winner: Levenberg-Marquardt on CAD edge -> image edge distances (px)
//     in the left AND the right image and stereo point -> CAD surface distances (mm)
//   8 uncertainty: cluster-robust covariance of the 6 pose parameters -> 1-sigma of the docking
//     point and normal; left-only vs right-only fit as an independent consistency check
//   9 output: pose of the body, 6-DoF pose of the docking interface, docking point + normal,
//     range, bearing, approach angle, lateral offset

#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "../config/Config.hpp"
#include "CubeSatModel.hpp"
#include "CubeSatPose.hpp"

namespace pe {

    // One of the 24 orientation hypotheses (step 5)
    struct SatHypothesis {
        SatPose pose;
        std::vector<int> faces;          // model face of every measured plate (index into model.faces)
        double edge = 0;                 // edge support of its visible CAD edges
        double inBox = 0;                // share of the points inside the box
        double total = 0;                // edge * inBox
    };

    // A hypothesis after the refinement on the image edges (step 6)
    struct SatCandidate {
        int firstRank = 0;               // rank after step 5 (0 = best)
        SatPose pose0;                   // plate pose (start)
        SatPose pyramidPose;             // after the coarse-to-fine stages
        int pyramidIterations = 0;
        SatPose pose;                    // after the short refinement on the sharp images
        std::vector<int> faces;
        double precision = 0, recall = 0, inBox = 0, score = 0;
    };

    // Everything steps 5-9 produce
    struct CubeSatEstimate {
        bool valid = false;
        std::string message;             // why not, if !valid

        std::vector<SatHypothesis> hypotheses;   // all 24, best first
        std::vector<SatCandidate> candidates;    // the refined ones, best first
        double margin = 0;                       // best score / second best score

        SatPose pose0;                   // plate pose of the winner
        SatPose pose;                    // final pose: X_cam = R x_model + t
        std::vector<int> faces;          // plates seen (model faces)
        std::vector<int> labels;         // final plate of every point (-1 = none)

        // fit quality (step 7)
        RefineStats fit;
        int iterations = 0;
        double edgeMedianPx = 0, edgeMedianLeftPx = 0, edgeMedianRightPx = 0;
        int nSurface = 0;
        double surfaceRmsMm = 0, surfaceSigmaMm = 0;
        double movedMm = 0, movedDeg = 0;        // from the plate pose to the final pose
        double inBox = 0;                        // share of the stereo points inside the fitted box
        bool reliable = false;                   // inBox >= minInBox; false = the box is not where the points are

        // uncertainty (step 8)
        PoseCov cov;
        cv::Matx33d covDock, covCentre, covNormal;
        double sigmaNormalDeg[2] = { 0, 0 };
        SatPose poseLeft, poseRight;             // edges of one camera only
        cv::Vec3d dockPointDiff;                 // left-only minus right-only
        double dockNormalDiffDeg = 0, rotationDiffDeg = 0;
        cv::Vec3d centreDiff;

        // docking interface (step 9)
        DockingInfo dock;

        double tHypotheses = 0, tRanking = 0, tRefinement = 0, tUncertainty = 0;   // seconds
    };

    // Steps 5-9.
    //   left, right  rectified IR pair (CV_64F)
    //   P            3D points on the satellite (mm, left camera frame)
    //   label        plate of every point after step 4 (-1 = none)
    //   normals      the 2 or 3 plate normals, pointing to the camera, right-handed if 3
    CubeSatEstimate estimateCubeSatPose(const cv::Mat& left, const cv::Mat& right, const std::vector<cv::Point3d>& P,
                                        const std::vector<int>& label, const std::vector<cv::Vec3d>& normals,
                                        const CubeSatModel& model, const CameraParams& cam, const CubeSatParams& p,
                                        bool verbose = true);

    // Steps 1-9 for one pair. Writes <outDir>/<name>_pose.png (overlay, left | right) and
    // <outDir>/<name>_pose.json (all numbers) and prints one line per step.
    CubeSatEstimate runCubeSatPair(const std::string& leftPath, const std::string& rightPath, const CubeSatModel& model,
                                   const CubeSatParams& p, const std::string& outDir, const std::string& name);

    // Runs <dataDir>/left_NNN.png + right_NNN.png for NNN = first..last and writes
    // <outDir>/cubesat_summary.txt (one line per pair). The STL is read from p.stlPath.
    // Returns 0 if at least one pose was found, 1 otherwise.
    int runCubeSat(const std::string& dataDir, const std::string& outDir, int first, int last,
                   const CubeSatParams& p = CubeSatParams());

}  // namespace pe
