#pragma once
// Every tunable number of the pipeline in one place.
// Add a new struct here for each new step (triangulation, plane fitting, ...).
#include <string>
#include <vector>

namespace pe {

    // Step 1 - Shi-Tomasi corners
    struct CornerParams {
        int window = 5;          // integration window (block size) for the structure tensor
        double quality = 0.01;   // keep scores above quality * max score
        int minDist = 6;         // min distance between corners (px)
        int maxCorners = 600;
        double harrisK = 0.05;   // Harris only: k in R = det(M) - k * tr(M)^2
    };

    // Step 2 - stereo matching along epipolar lines
    struct StereoParams {
        int half = 7;            // patch half size -> (2*half+1)^2 patch
        int dMin = 20;           // disparity search range (px)
        int dMax = 450;
        double minZncc = 0.8;    // a match must correlate at least this well
        double minUnique = 0.05; // best peak must beat the 2nd peak by this much
        int peakExclusion = 3;   // 2nd peak must be > this many px away from the best
        double lrTol = 1.0;      // allowed left-right disagreement (px)
    };

    // Step 3 - camera (ASSUMED values: read the real ones from the RealSense)
    struct CameraParams {
        double fx = 650.47, fy = 650.47;   // focal length (px)
        double cx = 655.07, cy = 401.28;   // principal point (px), 1280x800
        double baseline = 95.05;          // mm
    };

    struct PlaneParams {
        double threshold = 2.5; // mm
        double perpendicularityLimit = 0.35;  
        int iterations = 2000;
        int minInIiers = 4;
        int maxFaces = 3;
    };

    // Step 6 - cube pose from the faces
    struct PoseParams {
        double edge = 57.0;          // cube edge a (mm)
        int lmIterations = 30;
        double lambda0 = 1e-3;       // initial LM damping
        double huber = 1.0;          // mm, Huber threshold of the residuals
        double reassignTol = 2.5;    // mm, point-to-face tolerance for re-association
        int reassignRounds = 3;
        double inlierTol = 2.0;      // mm, residuals counted in the RMS
    };

    struct Config {
        CornerParams corners;
        StereoParams stereo;
        CameraParams camera;
        PlaneParams planes;
        PoseParams pose;
    };

    struct FaceIdParams {
        std::string modelPath = "data/rubik_model.json";
        double minCos = 0.3;          // sticker visible if its normal faces the camera at least this much
        double windowFrac = 0.2;      // sampling window radius as a fraction of a sticker (19 mm)
        double shiftRange = 25.0;     // mm, only used if a cube axis has no visible face
        double minMargin = 0.2;       // result is valid only if best - second best score >= this
        double plateauTol = 0.02;     // 2-face shift: scores within this of the best count as equally good
    };

    // CubeSat pipeline (src/pose/CubeSatPipeline): one stage of the coarse-to-fine edge refinement
    struct PyramidStage {
        double sigma;                    // sigma of the gradient filter (px)
        int rangePx;                     // search range along the edge normal (px)
        int maxIter;                     // LM iterations at most
    };

    // CubeSat pipeline (src/pose/CubeSatPipeline)
    struct CubeSatParams {
        std::string stlPath = "data/DTU_CubeSat.STL";

        // Steps 1-4 run the same code as for the Rubik's cube; only these numbers differ
        int maxCorners = 2500;
        int dMax = 480;                  // px, the satellite stands closer than the cube did
        double dbEps = 25.0;             // mm (sparse points on metal plates)
        int dbMinPts = 4;
        double regionRadius = 145.0;     // mm, half diagonal + half face: points this close to the cluster centre are kept
        double planeThreshold = 2.0;     // mm
        int planeMinInliers = 8;         // (Python: 6) with 6, fitFaces accepts a weak 7-point third plate on pair 069 and the pose fails

        // Step 5 - 24 orientation hypotheses
        double freeShiftRange = 20.0;    // mm, only 2 plates: slide along the unseen axis, the edges decide
        double freeShiftStep = 2.0;

        // Step 6 - ranking
        int topK = 6;                    // hypotheses refined on the image edges
        double minInBox = 0.75;          // share of the points that must lie inside the box
        std::vector<PyramidStage> pyramid = { {6.0, 24, 20}, {3.5, 14, 20}, {2.0, 8, 20} };
        std::vector<int> fineSchedule = { 3, 2 };   // search range (px) on the sharp images
        int fineIter = 8;                // step 6: sharp images, short

        // Step 7 - final refinement of the winner
        int finalIter = 30;              // sharp images, until convergence

        // Step 8 - uncertainty
        double covBlockMm = 20.0;        // block size of the cluster-robust covariance
    };

}  // namespace pe
