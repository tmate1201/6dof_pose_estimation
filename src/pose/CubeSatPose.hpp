#pragma once
// CubeSat pose estimation: the building blocks of steps 5-9.
// (Python: cubesat_pose_lib.py, parts B and C. Steps 1-4 are the same code as for the Rubik's cube.)
//
//   - box instead of cube: every face has its own plate offset and size (CubeSatModel)
//   - orientation: the 24 axis-aligned hypotheses are scored by how well the projected CAD EDGES lie
//     on image gradients in BOTH IR images (instead of sticker brightness)
//   - occlusion: z-buffer of the CAD surface for the hypothesised pose, hidden edges are not used
//   - refinement: Levenberg-Marquardt on CAD-edge-to-image-edge distances (left + right image, px)
//     together with the stereo-point-to-CAD-surface distances (mm)
//   - ranking of the hypotheses by precision x recall of the feature edges
//   - covariance of the pose, docking frame
//
// Everything here is written by hand; cv::Mat is only the image container (CV_64F, single channel).
// Units: mm, left IR camera frame (x right, y down, z forward). The right camera is the left one
// shifted by the baseline along x (rectified pair).

#include <array>
#include <vector>
#include <opencv2/core.hpp>
#include "../config/Config.hpp"
#include "CubeSatModel.hpp"

namespace pe {

    // Pose of the body: X_cam = R * x_model + t
    struct SatPose {
        cv::Matx33d R = cv::Matx33d::eye();
        cv::Vec3d t = cv::Vec3d(0, 0, 0);
    };

    // Smoothed image gradient and a robust scale (99th percentile of |g|) for normalising
    struct GradImage {
        cv::Mat gx, gy;
        double scale = 1.0;
    };
    typedef std::array<GradImage, 2> GradPair;   // [0] = left, [1] = right

    // Boolean image
    struct Mask {
        int rows = 0, cols = 0;
        std::vector<unsigned char> d;
        Mask() {}
        Mask(int r, int c) : rows(r), cols(c), d(static_cast<size_t>(r) * c, 0) {}
        unsigned char& at(int y, int x) { return d.data()[static_cast<size_t>(y) * cols + x]; }
        unsigned char at(int y, int x) const { return d.data()[static_cast<size_t>(y) * cols + x]; }
    };

    // ---------------------------------------------------------------- images
    // Separable convolution along one axis (0 = down the columns, 1 = along the rows), replicated border:
    // out(x) = sum_i k[i] * img(x + i - r)
    cv::Mat conv1d(const cv::Mat& img, const std::vector<double>& k, int axis);
    cv::Mat gaussSmooth(const cv::Mat& img, double sigma);
    // Gaussian smoothing, then Sobel ([1 2 1]/4 across, [1 0 -1]/2 along)
    GradImage gradientImage(const cv::Mat& gray, double sigma = 1.5);
    // Bilinear interpolation at a float position, clamped to the image
    double bilinear(const cv::Mat& img, double u, double v);
    // Thin image edges: non-maximum suppression of |g| along the gradient direction and a threshold lo * g99
    Mask edgeMap(const GradImage& g, double lo = 0.3);

    // ---------------------------------------------------------------- step 5: plates -> 24 hypotheses
    // Right-handed frame A whose first columns are the measured face normals (2 or 3 faces)
    cv::Matx33d frameFromNormals(const std::vector<cv::Vec3d>& normals);

    // Pose for one of the 24 hypotheses. R = A G maps model -> camera; the measured plate i is the model
    // face with normal m_i = G^T e_i. Each measured plate gives the translation along its normal:
    //     a_i . t = a_i . mean(points of plate i) - offset(model face m_i)
    // For an unseen axis (only 2 plates) the box is slid along that axis to the window (model length)
    // that holds the most points. faces = model face index of every measured plate.
    SatPose hypothesisPose(const std::vector<cv::Point3d>& P, const std::vector<int>& label, const cv::Matx33d& A,
                           const cv::Matx33d& G, const CubeSatModel& model, int nFaces, std::vector<int>& faces);

    // Levenberg-Marquardt on point-to-plate distances (the Rubik refineLM with one offset per face):
    //     r = a_k . (p - t) - offset_k,   a_k = R m_k
    void refinePlanesLM(const std::vector<cv::Point3d>& P, const std::vector<int>& label, SatPose& pose,
                        const CubeSatModel& model, const std::vector<int>& faces, int iters = 20, double huber = 1.0);

    // Point -> plate association: a point gets plate k if it lies inside that face's rectangle (+margin)
    // and within tol of its plate. inBox (optional) = share of the points inside the box at all.
    std::vector<int> assignPoints(const std::vector<cv::Point3d>& P, const SatPose& pose, const CubeSatModel& model,
                                  const std::vector<int>& faces, double* inBox = nullptr, double tol = 2.5, double margin = 3.0);

    // ---------------------------------------------------------------- CAD edges in the images
    // Indices of the CAD edge samples that the camera shifted by `shift` mm along x can see:
    //   1. at least one of the two adjacent mesh faces looks towards the camera (back-face culling)
    //   2. not hidden by other parts: z-buffer of the CAD surface samples on a coarse pixel grid
    // slopeTolerance = false: fixed depth tolerance of 3 mm (first scoring of the hypotheses)
    // slopeTolerance = true:  2.5 mm + 2 mm * |dZ/dx| of the steeper adjacent face, at most 12 mm.
    //   Inside one z-buffer cell a steep face covers a range of depths; a fixed tolerance would switch
    //   its own edges off at random.
    std::vector<int> visibleEdges(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam,
                                  int rows, int cols, double shift, bool slopeTolerance);

    // Mean edge support of the CAD edge samples `vis` in both images: per sample
    //     min(|g| / g99, 1) * |cos(gradient, edge normal)|
    double edgeScore(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam, const GradPair& grads,
                     const std::vector<int>& vis);

    // CAD edge -> image edge correspondences of one camera
    struct EdgeObs {
        int cam = 0;                       // 0 = left, 1 = right
        double shift = 0;                  // mm along x
        std::vector<int> idx;              // CAD edge sample
        std::vector<cv::Point2d> n;        // unit 2D normal of the projected edge
        std::vector<cv::Point2d> q;        // matched image edge position (px)
    };

    // For every visible CAD edge sample: 1D search along the edge normal (+-rangePx, 0.5 px steps).
    //   response   = |g . n|
    //   candidates = local maxima of the response along the search line
    //   choice     = max of response * exp(-s^2 / (2 (range/2)^2))   (prefer the nearer of two edges)
    //   accepted   if response > 0.25 * g99, the gradient direction is within acos(0.8) of the normal
    //              and the maximum is not at the end of the search line
    // Sub-pixel position from a parabola through the three responses around the maximum.
    EdgeObs edgeObservations(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam,
                             const GradImage& g, int camIndex, int rangePx);

    // r = n . (q - project(R x + t - shift)): signed distance (px) along the edge normal.
    // J (optional): derivative of the projection along n for X -> exp(w) (R x) + t + dt:
    //     a = (fx nx / Z, fy ny / Z, -(fx X nx + fy Y ny) / Z^2),  J = [Rx x a, a],  r(new) ~ r - J dx
    void edgeResiduals(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam,
                       const std::vector<EdgeObs>& obs, std::vector<double>& r, std::vector<cv::Vec6d>* J = nullptr);

    // ---------------------------------------------------------------- stereo points on the CAD surface
    struct SurfObs {
        std::vector<int> pt;               // index into P
        std::vector<int> s;                // surface sample
    };
    // Nearest surface sample within maxD whose normal faces the camera (one ICP association step)
    SurfObs surfaceObservations(const std::vector<cv::Point3d>& P, const SatPose& pose, const CubeSatModel& model,
                                double maxD = 4.0);
    // Point-to-plane residual (mm): r = n_c . (P - (R s + t)), n_c = R n_s.
    // J = [-(R s) x n_c, -n_c],  r(new) ~ r + J dx
    void surfaceResiduals(const std::vector<cv::Point3d>& P, const SatPose& pose, const CubeSatModel& model,
                          const SurfObs& obs, std::vector<double>& r, std::vector<cv::Vec6d>* J = nullptr);

    // ---------------------------------------------------------------- robust statistics
    double median(std::vector<double> v);
    double madSigma(const std::vector<double>& r);            // 1.4826 * median absolute deviation
    // IRLS weights. Huber (k = 1.345 sigma): 1 inside, k/|r| outside.
    // Tukey (c = 4.685 sigma): (1 - (r/c)^2)^2 inside, 0 outside.
    double robustWeight(double r, double sigma, bool tukey);
    double robustCost(double r, double sigma, bool tukey);    // the rho(r) that belongs to robustWeight

    // ---------------------------------------------------------------- steps 6-7: refinement
    struct RefineOptions {
        std::vector<int> schedule = { 12, 8, 6, 4, 3, 3, 2 };   // search range (px) of every iteration
        int maxIter = 30;                    // the last range is repeated up to here
        std::vector<int> cams = { 0, 1 };    // cameras used
        double minSigmaPx = 0.3, minSigmaMm = 0.3;
        double tolDeg = 0.01, tolMm = 0.02;  // converged when an accepted step is below both
        bool finalTukey = true;              // Tukey weights at the last range (Huber before)
        bool stopAny = false;                // allow the convergence test at every range
        double maxD = 4.0;                   // mm, association radius of the stereo points
    };

    struct RefineStats {
        int iter = 0;
        bool converged = false;
        int nEdge = 0, nEdgeLeft = 0, nEdgeRight = 0;
        double medianAbsPx = 0, sigmaEdgePx = 0;
        int nPoints = 0;
        double sigmaPointsMm = 0;
        double cost = 0, costAfter = 0, lambda = 0;
        double stepDeg = 0, stepMm = 0;
        int searchPx = 0;
    };

    // 6-DoF refinement of the CAD pose on both IR images. Outer loop (like ICP): for the current pose
    // find the correspondences (CAD edge -> image edge in every camera, stereo point -> nearest CAD
    // surface sample), then one Levenberg-Marquardt step on the 6 pose parameters for
    //     E = sum_edges w_i rho(r_i) / sigma_e^2 + sum_points rho(r_j) / sigma_p^2
    // sigma_e, sigma_p = robust scatter (MAD) of the two groups in this iteration, w_i = mm of CAD edge
    // the sample stands for. The step is accepted only if E decreases for the SAME correspondences
    // (lambda / 3), otherwise lambda * 10 and retry.
    // P = nullptr: edges only. history (optional) gets the stats of every iteration.
    RefineStats refinePose(SatPose& pose, const CubeSatModel& model, const CameraParams& cam, const GradPair& grads,
                           const std::vector<cv::Point3d>* P, const RefineOptions& opt,
                           std::vector<RefineStats>* history = nullptr);

    // Coarse-to-fine: refinePose() once per stage with increasingly sharp gradient images. With heavily
    // blurred images a CAD edge is attracted by an image edge many pixels away (wide basin of
    // convergence), later stages sharpen the match. pyramid[i] belongs to stages[i].
    RefineStats refinePosePyramid(SatPose& pose, const CubeSatModel& model, const CameraParams& cam,
                                  const std::vector<GradPair>& pyramid, const std::vector<PyramidStage>& stages,
                                  const std::vector<cv::Point3d>* P, std::vector<RefineStats>* history = nullptr);

    // Precision and recall of the FEATURE edges (pocket, holes, chips) in both images:
    //   precision: support of the visible CAD feature edges by the image gradient (as edgeScore,
    //              weighted by edge length)
    //   recall:    share of the image edge pixels inside the CAD silhouette (weighted by gradient
    //              strength, pixels within 3 px of a projected outline edge excluded) that lie within
    //              2 px of a projected CAD feature edge
    void precisionRecall(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam, const GradPair& grads,
                         const std::array<Mask, 2>& edgeMaps, double& precision, double& recall);

    // ---------------------------------------------------------------- step 8: uncertainty
    struct PoseCov {
        bool valid = false;
        cv::Matx66d C;                     // covariance of (w [rad], t [mm])
        int nBlocks = 0, nEdge = 0, nPoints = 0;
        double sigmaEdgePx = 0, sigmaPointsMm = 0;
    };
    // Cluster-robust ("sandwich") covariance of the pose at the solution:
    //     C = H^-1 (sum_b g_b g_b^T) H^-1 * B / (B - 6),   g_b = sum_{i in block b} w_i J_i r_i
    // blocks = CAD edge samples in the same blockMm cube of the model and the same camera (samples
    // along one edge share their errors); every stereo point is its own block.
    PoseCov poseCovariance(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam, const GradPair& grads,
                           const std::vector<cv::Point3d>* P, double blockMm = 20.0, int rangePx = 2);
    // Covariance (mm^2, camera frame) of the camera-frame position of a model point
    cv::Matx33d propagatePoint(const cv::Matx66d& C, const cv::Matx33d& R, const cv::Vec3d& xModel);
    // Covariance (rad^2) of the camera-frame direction R d; sigmaDeg = its two 1-sigma tilt angles
    cv::Matx33d propagateDirection(const cv::Matx66d& C, const cv::Matx33d& R, const cv::Vec3d& dModel, double sigmaDeg[2]);

    // ---------------------------------------------------------------- step 9: docking frame
    // Docking frame D (model axes: x_D = +Y rail axis = long side of the pocket, y_D = -Z,
    // z_D = -X = outward normal of the docking face), origin = centre of the pocket opening.
    struct DockingInfo {
        cv::Matx33d R;                     // columns: x_D, y_D, z_D in the camera frame
        cv::Vec3d point;                   // docking point in the camera frame (mm)
        double rangeMm = 0;                // camera -> docking point
        double bearingAzDeg = 0, bearingElDeg = 0;
        cv::Vec3d cameraInDock;            // camera position in the docking frame
        double lateralOffsetMm = 0;        // length of its (x, y) part
        double approachAngleDeg = 0;       // optical axis vs. inward docking axis, 0 = straight in
        double facingCos = 0;              // > 0: the docking face looks towards the camera
        double rollDeg = 0, pitchDeg = 0, yawDeg = 0;   // relative to the aligned attitude
    };
    DockingInfo dockingFrame(const SatPose& pose, const CubeSatModel& model);

    double rotAngleDeg(const cv::Matx33d& R);     // rotation angle of R (deg)

}  // namespace pe
