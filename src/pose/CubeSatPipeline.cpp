#include "CubeSatPipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "../features/ShiTomasi.hpp"
#include "../stereo/StereoMatcher.hpp"
#include "../reconstruction/Triangulation.hpp"
#include "../../Object_isolation.hpp"   // dbScan
#include "../../PlaneFit.hpp"           // fitFaces
#include "CubePose.hpp"                 // faceLabels, col, vec
#include "FaceId.hpp"                   // cubeRotations: the 24 axis rotations

namespace pe {

    namespace {

        const double kPi = 3.14159265358979323846;

        double secondsSince(const std::chrono::steady_clock::time_point& t0) {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }

        // number -> text with a fixed number of decimals
        std::string fmt(double v, int prec = 2) {
            std::ostringstream o;
            o << std::fixed << std::setprecision(prec) << v;
            return o.str();
        }

        // "-X dock" -> "-X"
        std::string shortName(const std::string& name) { return name.substr(0, name.find(' ')); }

        std::string faceList(const CubeSatModel& model, const std::vector<int>& faces, bool full) {
            std::string s = "[";
            for (size_t i = 0; i < faces.size(); ++i)
                s += (i ? ", " : "") + (full ? model.faces[faces[i]].name : shortName(model.faces[faces[i]].name));
            return s + "]";
        }

        cv::Mat loadGray(const std::string& path) {
            cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
            if (!img.empty()) img.convertTo(img, CV_64F);
            return img;
        }

        cv::Point pixel(const cv::Vec3d& X, const CameraParams& cam) {
            const cv::Point2d p = project(cv::Point3d(X[0], X[1], X[2]), cam);
            return cv::Point(cvRound(p.x), cvRound(p.y));
        }

        // What steps 1-4 found (for the overlay and the json)
        struct StereoInput {
            MatchStats stats;
            std::vector<StereoMatch> matches;
            std::vector<int> pointOf;              // match -> index into P, -1 = not on the satellite
            std::vector<cv::Point3d> P;            // points on the satellite
            int clusterSize = 0;
            std::vector<double> plateAnglesDeg, plateRmsMm;
            std::vector<int> platePoints;
            double tStereo = 0;
        };

        // Left | right overlay: matched points (by plate), visible CAD edges (green, each camera with its
        // own occlusion test), docking frame (red = outward normal 50 mm, yellow / cyan = in-plane axes)
        cv::Mat drawOverlay(const cv::Mat& left, const cv::Mat& right, const StereoInput& in, const CubeSatEstimate& est,
                            const CubeSatModel& model, const CameraParams& cam, const std::vector<std::string>& lines) {
            const cv::Scalar plateColour[3] = { cv::Scalar(214, 120, 42), cv::Scalar(52, 104, 235), cv::Scalar(122, 175, 27) };
            const cv::Mat* images[2] = { &left, &right };
            cv::Mat panels[2];
            for (int ci = 0; ci < 2; ++ci) {
                const double shift = ci == 0 ? 0.0 : cam.baseline;
                const cv::Vec3d sh(shift, 0.0, 0.0);
                cv::Mat img;
                images[ci]->convertTo(img, CV_8U);
                cv::cvtColor(img, img, cv::COLOR_GRAY2BGR);

                // CAD edges: every sample stands for a short piece of its edge
                const std::vector<int> vis = visibleEdges(est.pose, model, cam, left.rows, left.cols, shift, true);
                for (int e : vis) {
                    const cv::Vec3d half = model.edgeDir[e] * (model.edgeLen[e] / 2.0);
                    const cv::Vec3d a = est.pose.R * (model.edgePts[e] - half) + est.pose.t - sh;
                    const cv::Vec3d b = est.pose.R * (model.edgePts[e] + half) + est.pose.t - sh;
                    cv::line(img, pixel(a, cam), pixel(b, cam), cv::Scalar(60, 230, 60), 1, cv::LINE_AA);
                }
                // matched corners, coloured by their plate
                if (ci == 0)
                    for (size_t i = 0; i < in.matches.size(); ++i) {
                        const int k = in.pointOf[i] >= 0 ? est.labels[in.pointOf[i]] : -1;
                        cv::circle(img, cv::Point(in.matches[i].xL, in.matches[i].y), 3,
                                   k >= 0 ? plateColour[k % 3] : cv::Scalar(150, 150, 150), cv::FILLED, cv::LINE_AA);
                    }
                // docking frame
                const cv::Vec3d o = est.dock.point - sh;
                const cv::Scalar axisColour[3] = { cv::Scalar(0, 220, 255), cv::Scalar(255, 220, 0), cv::Scalar(40, 40, 240) };
                const double axisLength[3] = { 30.0, 30.0, 50.0 };
                const int axisThickness[3] = { 2, 2, 3 };
                for (int k = 0; k < 3; ++k)
                    cv::arrowedLine(img, pixel(o, cam), pixel(o + col(est.dock.R, k) * axisLength[k], cam), axisColour[k],
                                    axisThickness[k], cv::LINE_AA, 0, 0.2);
                cv::circle(img, pixel(o, cam), 5, cv::Scalar(40, 40, 240), cv::FILLED, cv::LINE_AA);
                panels[ci] = img;
            }
            cv::Mat out;
            cv::hconcat(panels[0], panels[1], out);
            for (size_t i = 0; i < lines.size(); ++i) {
                const cv::Point at(10, 28 + 26 * static_cast<int>(i));
                cv::putText(out, lines[i], at, cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
                cv::putText(out, lines[i], at, cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
            }
            return out;
        }

        // ---------------------------------------------------------------- json
        std::string jsonVec(const cv::Vec3d& v, int prec) {
            return "[" + fmt(v[0], prec) + ", " + fmt(v[1], prec) + ", " + fmt(v[2], prec) + "]";
        }
        std::string jsonMat(const cv::Matx33d& M, int prec) {
            std::string s = "[";
            for (int i = 0; i < 3; ++i)
                s += std::string(i ? ", " : "") + "[" + fmt(M(i, 0), prec) + ", " + fmt(M(i, 1), prec) + ", " + fmt(M(i, 2), prec) + "]";
            return s + "]";
        }
        std::string jsonList(const std::vector<double>& v, int prec) {
            std::string s = "[";
            for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + fmt(v[i], prec);
            return s + "]";
        }
        std::string jsonNames(const CubeSatModel& model, const std::vector<int>& faces) {
            std::string s = "[";
            for (size_t i = 0; i < faces.size(); ++i) s += std::string(i ? ", " : "") + "\"" + model.faces[faces[i]].name + "\"";
            return s + "]";
        }

        // Same keys as the *_pose.json of cubesat_pose.py, so that the two can be compared directly
        void writeJson(const std::string& path, const std::string& leftFile, const std::string& rightFile, const StereoInput& in,
                       const CubeSatEstimate& est, const CubeSatModel& model, const CubeSatParams& p) {
            const DockingInfo& d = est.dock;
            std::ofstream f(path);
            f << "{\n"
              << "  \"left\": \"" << leftFile << "\",\n"
              << "  \"right\": \"" << rightFile << "\",\n"
              << "  \"model\": \"" << p.stlPath << "\",\n"
              << "  \"R_model_to_cam\": " << jsonMat(est.pose.R, 7) << ",\n"
              << "  \"t_mm\": " << jsonVec(est.pose.t, 3) << ",\n"
              << "  \"T_cam_dock\": [";
            for (int i = 0; i < 3; ++i)
                f << "[" << fmt(d.R(i, 0), 6) << ", " << fmt(d.R(i, 1), 6) << ", " << fmt(d.R(i, 2), 6) << ", " << fmt(d.point[i], 6) << "], ";
            f << "[0.0, 0.0, 0.0, 1.0]],\n"
              << "  \"dock_point_mm\": " << jsonVec(d.point, 3) << ",\n"
              << "  \"dock_normal\": " << jsonVec(col(d.R, 2), 6) << ",\n"
              << "  \"dock_x_axis\": " << jsonVec(col(d.R, 0), 6) << ",\n"
              << "  \"dock_y_axis\": " << jsonVec(col(d.R, 1), 6) << ",\n"
              << "  \"dock_facing_cos\": " << fmt(d.facingCos, 6) << ",\n"
              << "  \"docking\": {\n"
              << "    \"range_mm\": " << fmt(d.rangeMm, 4) << ",\n"
              << "    \"bearing_deg\": [" << fmt(d.bearingAzDeg, 4) << ", " << fmt(d.bearingElDeg, 4) << "],\n"
              << "    \"camera_in_dock_mm\": " << jsonVec(d.cameraInDock, 4) << ",\n"
              << "    \"lateral_offset_mm\": " << fmt(d.lateralOffsetMm, 4) << ",\n"
              << "    \"approach_angle_deg\": " << fmt(d.approachAngleDeg, 4) << ",\n"
              << "    \"facing_cos\": " << fmt(d.facingCos, 6) << ",\n"
              << "    \"roll_pitch_yaw_deg\": [" << fmt(d.rollDeg, 4) << ", " << fmt(d.pitchDeg, 4) << ", " << fmt(d.yawDeg, 4) << "]\n"
              << "  },\n"
              << "  \"uncertainty\": {\n"
              << "    \"note\": \"formal = cluster-robust covariance of the fit (statistical precision only); split_left_right = "
                 "difference between a left-only and a right-only fit (includes systematic effects)\",\n";
            if (est.cov.valid) {
                const cv::Matx66d& C = est.cov.C;
                f << "    \"dock_point_sigma_mm\": [" << fmt(std::sqrt(est.covDock(0, 0)), 4) << ", " << fmt(std::sqrt(est.covDock(1, 1)), 4)
                  << ", " << fmt(std::sqrt(est.covDock(2, 2)), 4) << "],\n"
                  << "    \"dock_point_cov_mm2\": " << jsonMat(est.covDock, 6) << ",\n"
                  << "    \"dock_normal_sigma_deg\": [" << fmt(est.sigmaNormalDeg[0], 4) << ", " << fmt(est.sigmaNormalDeg[1], 4) << "],\n"
                  << "    \"centre_sigma_mm\": [" << fmt(std::sqrt(est.covCentre(0, 0)), 4) << ", " << fmt(std::sqrt(est.covCentre(1, 1)), 4)
                  << ", " << fmt(std::sqrt(est.covCentre(2, 2)), 4) << "],\n"
                  << "    \"rotation_sigma_deg\": [" << fmt(std::sqrt(C(0, 0)) * 180.0 / kPi, 4) << ", " << fmt(std::sqrt(C(1, 1)) * 180.0 / kPi, 4)
                  << ", " << fmt(std::sqrt(C(2, 2)) * 180.0 / kPi, 4) << "],\n"
                  << "    \"pose_cov_6x6\": [";
                for (int i = 0; i < 6; ++i) {
                    f << (i ? ", " : "") << "[";
                    for (int j = 0; j < 6; ++j) f << (j ? ", " : "") << std::scientific << std::setprecision(8) << C(i, j);
                    f << "]";
                }
                f << std::defaultfloat << "],\n"
                  << "    \"n_blocks\": " << est.cov.nBlocks << ",\n";
            }
            f << "    \"split_left_right\": {\n"
              << "      \"dock_point_diff_mm\": " << jsonVec(est.dockPointDiff, 3) << ",\n"
              << "      \"dock_point_diff_norm_mm\": " << fmt(cv::norm(est.dockPointDiff), 4) << ",\n"
              << "      \"dock_normal_diff_deg\": " << fmt(est.dockNormalDiffDeg, 4) << ",\n"
              << "      \"rotation_diff_deg\": " << fmt(est.rotationDiffDeg, 4) << ",\n"
              << "      \"centre_diff_mm\": " << jsonVec(est.centreDiff, 3) << "\n"
              << "    }\n"
              << "  },\n"
              << "  \"plates_seen\": " << jsonNames(model, est.faces) << ",\n"
              << "  \"plate_angles_deg\": " << jsonList(in.plateAnglesDeg, 3) << ",\n"
              << "  \"plate_rms_mm_step4\": " << jsonList(in.plateRmsMm, 3) << ",\n"
              << "  \"best_over_second\": " << fmt(est.margin, 4) << ",\n"
              << "  \"hypotheses\": [\n";
            for (size_t i = 0; i < est.candidates.size(); ++i) {
                const SatCandidate& c = est.candidates[i];
                f << "    {\"faces\": " << jsonNames(model, c.faces) << ", \"precision\": " << fmt(c.precision, 4) << ", \"recall\": "
                  << fmt(c.recall, 4) << ", \"in_box\": " << fmt(c.inBox, 4) << ", \"score\": " << fmt(c.score, 4)
                  << ", \"first_rank\": " << c.firstRank + 1 << "}" << (i + 1 < est.candidates.size() ? "," : "") << "\n";
            }
            f << "  ],\n"
              << "  \"fit\": {\n"
              << "    \"iterations\": " << est.iterations << ",\n"
              << "    \"converged\": " << (est.fit.converged ? "true" : "false") << ",\n"
              << "    \"n_edge\": " << est.fit.nEdge << ",\n"
              << "    \"n_edge_left\": " << est.fit.nEdgeLeft << ",\n"
              << "    \"n_edge_right\": " << est.fit.nEdgeRight << ",\n"
              << "    \"edge_median_abs_px\": " << fmt(est.edgeMedianPx, 4) << ",\n"
              << "    \"edge_median_abs_px_left\": " << fmt(est.edgeMedianLeftPx, 4) << ",\n"
              << "    \"edge_median_abs_px_right\": " << fmt(est.edgeMedianRightPx, 4) << ",\n"
              << "    \"edge_sigma_px\": " << fmt(est.fit.sigmaEdgePx, 4) << ",\n"
              << "    \"n_stereo_points\": " << est.nSurface << ",\n"
              << "    \"surface_rms_mm\": " << fmt(est.surfaceRmsMm, 4) << ",\n"
              << "    \"surface_sigma_mm\": " << fmt(est.surfaceSigmaMm, 4) << ",\n"
              << "    \"moved_from_plate_pose_mm\": " << fmt(est.movedMm, 4) << ",\n"
              << "    \"moved_from_plate_pose_deg\": " << fmt(est.movedDeg, 4) << ",\n"
              << "    \"in_box\": " << fmt(est.inBox, 4) << ",\n"
              << "    \"reliable\": " << (est.reliable ? "true" : "false") << "\n"
              << "  },\n"
              << "  \"match_stats\": {\"corners\": " << in.stats.corners << ", \"no_peak\": " << in.stats.noPeak << ", \"low_score\": "
              << in.stats.lowScore << ", \"ambiguous\": " << in.stats.ambiguous << ", \"failed_lr\": " << in.stats.failedLR
              << ", \"matched\": " << in.stats.matched << "},\n"
              << "  \"n_points\": " << in.P.size() << ",\n"
              << "  \"timing_s\": {\"corners+matching\": " << fmt(in.tStereo, 2) << ", \"hypotheses\": " << fmt(est.tHypotheses, 2)
              << ", \"ranking\": " << fmt(est.tRanking, 2) << ", \"refinement\": " << fmt(est.tRefinement, 2) << ", \"uncertainty\": "
              << fmt(est.tUncertainty, 2) << "}\n"
              << "}\n";
        }

    }  // namespace

    // ============================================================================ steps 5-9

    CubeSatEstimate estimateCubeSatPose(const cv::Mat& left, const cv::Mat& right, const std::vector<cv::Point3d>& P,
                                        const std::vector<int>& label, const std::vector<cv::Vec3d>& normals,
                                        const CubeSatModel& model, const CameraParams& cam, const CubeSatParams& p, bool verbose) {
        CubeSatEstimate est;
        const int nf = static_cast<int>(normals.size());
        if (nf < 2) {
            est.message = "fewer than 2 plates";
            return est;
        }
        const int rows = left.rows, cols = left.cols;

        // ---- gradient images: sharp (sigma 1.5) for scoring and the final fit, blurred ones for the
        //      coarse-to-fine stages; thin edge maps for the recall
        auto t0 = std::chrono::steady_clock::now();
        const GradPair grads = { gradientImage(left, 1.5), gradientImage(right, 1.5) };
        std::vector<GradPair> pyramid;
        for (const PyramidStage& s : p.pyramid) pyramid.push_back({ gradientImage(left, s.sigma), gradientImage(right, s.sigma) });
        const std::array<Mask, 2> edgeMaps = { edgeMap(grads[0]), edgeMap(grads[1]) };

        // ---- step 5: all 24 axis hypotheses, each with its own translation, plate LM and first edge score
        const cv::Matx33d A = frameFromNormals(normals);
        const std::vector<cv::Matx33d> rotations = cubeRotations();
        std::vector<double> shifts = { 0.0 };
        cv::Vec3d freeAxis(0, 0, 0);
        if (nf == 2) {                                           // slide along the unseen axis, the edges decide
            shifts.clear();
            for (double s = -p.freeShiftRange; s <= p.freeShiftRange + 1e-6; s += p.freeShiftStep) shifts.push_back(s);
            freeAxis = normals[0].cross(normals[1]);
        }
        for (const cv::Matx33d& G : rotations) {
            SatHypothesis h;
            h.pose = hypothesisPose(P, label, A, G, model, nf, h.faces);
            refinePlanesLM(P, label, h.pose, model, h.faces);
            const std::vector<int> label2 = assignPoints(P, h.pose, model, h.faces);
            refinePlanesLM(P, label2, h.pose, model, h.faces);

            const std::vector<int> vis = visibleEdges(h.pose, model, cam, rows, cols, 0.0, false);   // one occlusion test per hypothesis
            const cv::Vec3d tPlates = h.pose.t;
            bool first = true;
            for (double s : shifts) {
                SatPose q = h.pose;
                q.t = tPlates + s * freeAxis;
                const double score = edgeScore(q, model, cam, grads, vis);
                if (first || score > h.edge) {
                    h.edge = score;
                    h.pose.t = q.t;
                    first = false;
                }
            }
            assignPoints(P, h.pose, model, h.faces, &h.inBox);
            h.total = h.edge * h.inBox;
            est.hypotheses.push_back(h);
        }
        std::stable_sort(est.hypotheses.begin(), est.hypotheses.end(),
                         [](const SatHypothesis& a, const SatHypothesis& b) { return a.total > b.total; });
        est.tHypotheses = secondsSince(t0);
        if (verbose)
            std::cout << "5    24 hypotheses, best first score " << fmt(est.hypotheses[0].total, 3) << " "
                      << faceList(model, est.hypotheses[0].faces, true) << ", 2nd " << fmt(est.hypotheses[1].total, 3) << ", last "
                      << fmt(est.hypotheses.back().total, 3) << "\n";

        // ---- step 6: refine the best topK on the image edges, rank by precision x recall of the feature edges
        t0 = std::chrono::steady_clock::now();
        RefineOptions fine;
        fine.schedule = p.fineSchedule;
        fine.maxIter = p.fineIter;
        const int nCand = std::min(p.topK, static_cast<int>(est.hypotheses.size()));
        for (int k = 0; k < nCand; ++k) {
            const SatHypothesis& h = est.hypotheses[k];
            SatCandidate c;
            c.firstRank = k;
            c.faces = h.faces;
            c.pose0 = h.pose;
            SatPose pose = h.pose;
            std::vector<RefineStats> history;
            refinePosePyramid(pose, model, cam, pyramid, p.pyramid, &P, &history);
            c.pyramidPose = pose;
            c.pyramidIterations = static_cast<int>(history.size());
            refinePose(pose, model, cam, grads, &P, fine);
            c.pose = pose;
            precisionRecall(pose, model, cam, grads, edgeMaps, c.precision, c.recall);
            assignPoints(P, pose, model, c.faces, &c.inBox);
            c.score = c.precision * c.recall * (c.inBox >= p.minInBox ? 1.0 : 0.5);   // size check only as a gate
            est.candidates.push_back(c);
            if (verbose)
                std::cout << "6    #" << k + 1 << " " << std::left << std::setw(16) << faceList(model, c.faces, false) << std::right
                          << " precision " << fmt(c.precision, 3) << "  recall " << fmt(c.recall, 3) << "  in box "
                          << fmt(c.inBox, 2) << "  -> score " << fmt(c.score, 3) << "\n";
        }
        std::stable_sort(est.candidates.begin(), est.candidates.end(),
                         [](const SatCandidate& a, const SatCandidate& b) { return a.score > b.score; });
        const SatCandidate best = est.candidates[0];
        est.margin = est.candidates.size() > 1 ? best.score / std::max(est.candidates[1].score, 1e-9)
                                               : std::numeric_limits<double>::infinity();
        est.tRanking = secondsSince(t0);
        if (verbose) std::cout << "6    chosen " << faceList(model, best.faces, true) << "  (best / 2nd = " << fmt(est.margin, 2) << ")\n";

        // ---- step 7: final refinement of the winner until convergence. It continues from the winner's
        //      coarse-to-fine result of step 6 (the same computation, so it is not repeated).
        t0 = std::chrono::steady_clock::now();
        RefineOptions last;
        last.schedule = p.fineSchedule;
        last.maxIter = p.finalIter;
        est.pose0 = best.pose0;
        est.faces = best.faces;
        est.pose = best.pyramidPose;
        std::vector<RefineStats> history;
        est.fit = refinePose(est.pose, model, cam, grads, &P, last, &history);
        est.iterations = best.pyramidIterations + static_cast<int>(history.size());
        est.tRefinement = secondsSince(t0);
        if (est.fit.iter == 0) {
            est.message = "too few CAD edges found in the images";
            return est;
        }

        // quality of the fit at the solution
        const int lastRange = p.fineSchedule.back();
        std::vector<EdgeObs> obs;
        for (int ci = 0; ci < 2; ++ci) obs.push_back(edgeObservations(est.pose, model, cam, grads[ci], ci, lastRange));
        std::vector<double> rEdge, rSurf, absAll, absLeft, absRight;
        edgeResiduals(est.pose, model, cam, obs, rEdge);
        for (size_t i = 0; i < rEdge.size(); ++i) {
            absAll.push_back(std::abs(rEdge[i]));
            (i < obs[0].idx.size() ? absLeft : absRight).push_back(std::abs(rEdge[i]));
        }
        est.edgeMedianPx = median(absAll);
        est.edgeMedianLeftPx = median(absLeft);
        est.edgeMedianRightPx = median(absRight);
        const SurfObs sobs = surfaceObservations(P, est.pose, model);
        surfaceResiduals(P, est.pose, model, sobs, rSurf);
        double sum2 = 0.0;
        for (double v : rSurf) sum2 += v * v;
        est.nSurface = static_cast<int>(rSurf.size());
        est.surfaceRmsMm = rSurf.empty() ? 0.0 : std::sqrt(sum2 / rSurf.size());
        est.surfaceSigmaMm = rSurf.empty() ? 0.0 : madSigma(rSurf);
        est.labels = assignPoints(P, est.pose, model, est.faces, &est.inBox);
        est.reliable = est.inBox >= p.minInBox;
        est.movedMm = cv::norm(est.pose.t - est.pose0.t);
        est.movedDeg = rotAngleDeg(est.pose.R * est.pose0.R.t());
        if (verbose)
            std::cout << "7    " << est.iterations << " iterations (" << (est.fit.converged ? "converged" : "NOT converged") << "), "
                      << est.fit.nEdge << " edge samples (L " << est.fit.nEdgeLeft << ", R " << est.fit.nEdgeRight << "), median |r| "
                      << fmt(est.edgeMedianPx) << " px (L " << fmt(est.edgeMedianLeftPx) << ", R " << fmt(est.edgeMedianRightPx)
                      << "), sigma " << fmt(est.fit.sigmaEdgePx) << " px; " << est.nSurface << " stereo points on the CAD surface, rms "
                      << fmt(est.surfaceRmsMm) << " mm (sigma " << fmt(est.surfaceSigmaMm) << "); moved " << fmt(est.movedMm, 1)
                      << " mm / " << fmt(est.movedDeg) << " deg from the plate pose\n";

        // ---- step 8: uncertainty
        t0 = std::chrono::steady_clock::now();
        est.cov = poseCovariance(est.pose, model, cam, grads, &P, p.covBlockMm);
        if (est.cov.valid) {
            est.covDock = propagatePoint(est.cov.C, est.pose.R, model.dockPoint);
            est.covNormal = propagateDirection(est.cov.C, est.pose.R, model.dockNormal, est.sigmaNormalDeg);
            est.covCentre = propagatePoint(est.cov.C, est.pose.R, cv::Vec3d(0, 0, 0));
        }
        // the same start, the edges of one camera each (no stereo points): an independent consistency check
        RefineOptions single = last;
        est.poseLeft = est.pose;
        single.cams = { 0 };
        refinePose(est.poseLeft, model, cam, grads, nullptr, single);
        est.poseRight = est.pose;
        single.cams = { 1 };
        refinePose(est.poseRight, model, cam, grads, nullptr, single);
        est.dockPointDiff = (est.poseLeft.R * model.dockPoint + est.poseLeft.t) - (est.poseRight.R * model.dockPoint + est.poseRight.t);
        const double cosN = (est.poseLeft.R * model.dockNormal).dot(est.poseRight.R * model.dockNormal);
        est.dockNormalDiffDeg = std::acos(std::min(std::max(cosN, -1.0), 1.0)) * 180.0 / kPi;
        est.rotationDiffDeg = rotAngleDeg(est.poseLeft.R * est.poseRight.R.t());
        est.centreDiff = est.poseLeft.t - est.poseRight.t;
        est.tUncertainty = secondsSince(t0);
        if (verbose) {
            std::cout << "8    ";
            if (est.cov.valid)
                std::cout << "formal 1-sigma: docking point (" << fmt(std::sqrt(est.covDock(0, 0))) << ", " << fmt(std::sqrt(est.covDock(1, 1)))
                          << ", " << fmt(std::sqrt(est.covDock(2, 2))) << ") mm, normal " << fmt(est.sigmaNormalDeg[0]) << " deg ("
                          << est.cov.nBlocks << " blocks); ";
            std::cout << "left-only vs right-only fit: docking point " << fmt(cv::norm(est.dockPointDiff)) << " mm, normal "
                      << fmt(est.dockNormalDiffDeg) << " deg apart\n";
        }

        // ---- step 9: docking interface in the left IR frame
        est.dock = dockingFrame(est.pose, model);
        est.valid = true;
        if (verbose) {
            const DockingInfo& d = est.dock;
            const cv::Vec3d n = col(d.R, 2);
            std::cout << "9    docking point (" << fmt(d.point[0], 1) << ", " << fmt(d.point[1], 1) << ", " << fmt(d.point[2], 1)
                      << ") mm, normal (" << fmt(n[0], 3) << ", " << fmt(n[1], 3) << ", " << fmt(n[2], 3) << "), "
                      << (d.facingCos > 0 ? "faces the camera" : "turned away") << " (cos " << fmt(d.facingCos) << ")\n"
                      << "     range " << fmt(d.rangeMm, 1) << " mm, bearing az " << fmt(d.bearingAzDeg, 1) << " / el "
                      << fmt(d.bearingElDeg, 1) << " deg, approach angle " << fmt(d.approachAngleDeg, 1) << " deg, lateral offset "
                      << fmt(d.lateralOffsetMm, 1) << " mm, roll/pitch/yaw (" << fmt(d.rollDeg, 1) << ", " << fmt(d.pitchDeg, 1) << ", "
                      << fmt(d.yawDeg, 1) << ") deg\n"
                      << "     satellite centre (" << fmt(est.pose.t[0], 1) << ", " << fmt(est.pose.t[1], 1) << ", "
                      << fmt(est.pose.t[2], 1) << ") mm\n";
            if (!est.reliable)
                std::cout << "     WARNING: only " << fmt(100.0 * est.inBox, 0) << " % of the stereo points lie inside the fitted box"
                          << " -> this pose is NOT reliable (the plates of step 4 did not fit the body)\n";
        }
        return est;
    }

    // ============================================================================ steps 1-9 for one pair

    CubeSatEstimate runCubeSatPair(const std::string& leftPath, const std::string& rightPath, const CubeSatModel& model,
                                   const CubeSatParams& p, const std::string& outDir, const std::string& name) {
        CubeSatEstimate none;
        const cv::Mat left = loadGray(leftPath);
        const cv::Mat right = loadGray(rightPath);
        if (left.empty() || right.empty()) {
            none.message = "cannot read " + leftPath + " / " + rightPath;
            std::cout << "\n=== " << name << ": " << none.message << "\n";
            return none;
        }
        std::cout << "\n=== " << name << "  (" << left.cols << "x" << left.rows << ")\n";

        // the Rubik's cube settings, with the CubeSat numbers
        Config cfg;
        cfg.corners.maxCorners = p.maxCorners;
        cfg.stereo.dMax = p.dMax;
        cfg.planes.threshold = p.planeThreshold;
        cfg.planes.minInIiers = p.planeMinInliers;
        CameraParams cam = cfg.camera;

        // ---- steps 1-2: corners + stereo matches
        StereoInput in;
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<Corner> corners = detectCorners(left, cfg.corners, cfg.stereo.half + 1);
        in.matches = matchCorners(left, right, corners, cfg.stereo, &in.stats);
        in.tStereo = secondsSince(t0);
        std::cout << "1-2  " << in.stats.corners << " corners -> " << in.stats.matched << " matches  (rejected: " << in.stats.noPeak
                  << " no peak, " << in.stats.lowScore << " low ZNCC, " << in.stats.ambiguous << " ambiguous, " << in.stats.failedLR
                  << " failed L/R)\n";

        // ---- step 3: 3D points; the nearest cluster is the satellite. The plates give few and sparse
        //      points, so every point within regionRadius of the cluster centre is kept.
        const std::vector<cv::Point3d> cluster = dbScan(in.matches, cam, p.dbEps, p.dbMinPts);
        in.clusterSize = static_cast<int>(cluster.size());
        if (cluster.empty()) {
            none.message = "no cluster found";
            std::cout << "3    " << none.message << "\n";
            return none;
        }
        cv::Point3d centre(0, 0, 0);
        for (const cv::Point3d& q : cluster) centre += q;
        centre *= 1.0 / cluster.size();
        double zMin = 1e9, zMax = 0.0;
        in.pointOf.assign(in.matches.size(), -1);
        for (size_t i = 0; i < in.matches.size(); ++i) {
            const cv::Point3d q = triangulate(in.matches[i], cam);
            if (cv::norm(q - centre) >= p.regionRadius) continue;
            in.pointOf[i] = static_cast<int>(in.P.size());
            in.P.push_back(q);
            zMin = std::min(zMin, q.z);
            zMax = std::max(zMax, q.z);
        }
        std::cout << "3    DBSCAN cluster " << cluster.size() << " pts, region " << in.P.size() << " points, Z " << fmt(zMin, 0) << "-"
                  << fmt(zMax, 0) << " mm\n";

        // ---- step 4: plates
        std::vector<Plane> faces = fitFaces(in.P, cfg.planes);
        const std::vector<int> label = faceLabels(in.P, faces);              // also makes the face order right-handed
        std::vector<cv::Vec3d> normals;
        for (const Plane& f : faces) {
            normals.push_back(vec(f.normal));
            in.platePoints.push_back(static_cast<int>(f.indices.size()));
            in.plateRmsMm.push_back(f.rms);
        }
        for (size_t i = 0; i < normals.size(); ++i)
            for (size_t j = i + 1; j < normals.size(); ++j)
                in.plateAnglesDeg.push_back(std::acos(std::min(std::abs(normals[i].dot(normals[j])), 1.0)) * 180.0 / kPi);
        std::cout << "4    " << faces.size() << " plates, points [";
        for (size_t i = 0; i < in.platePoints.size(); ++i) std::cout << (i ? ", " : "") << in.platePoints[i];
        std::cout << "], angles " << jsonList(in.plateAnglesDeg, 1) << " deg, rms " << jsonList(in.plateRmsMm, 2) << " mm\n";
        if (faces.size() < 2) {
            none.message = "fewer than 2 plates";
            std::cout << "     " << none.message << " -> no pose\n";
            return none;
        }

        // ---- steps 5-9
        CubeSatEstimate est = estimateCubeSatPose(left, right, in.P, label, normals, model, cam, p, true);
        if (!est.valid) {
            std::cout << "     no pose: " << est.message << "\n";
            return est;
        }

        // ---- output: overlay and json
        const DockingInfo& d = est.dock;
        const cv::Vec3d n = col(d.R, 2);
        std::string seen;
        for (size_t i = 0; i < est.faces.size(); ++i) seen += (i ? ", " : "") + model.faces[est.faces[i]].name;
        std::vector<std::string> lines = {
            std::to_string(in.stats.matched) + "/" + std::to_string(in.stats.corners) + " matches, " + std::to_string(in.P.size()) +
                " on satellite, " + std::to_string(faces.size()) + " plates",
            "faces: " + seen + "  (best/2nd " + fmt(est.margin) + ")",
            "edges " + fmt(est.edgeMedianPx) + " px median, stereo points " + fmt(est.surfaceRmsMm) + " mm rms to CAD",
            "dock (" + fmt(d.point[0], 0) + ", " + fmt(d.point[1], 0) + ", " + fmt(d.point[2], 0) + ") mm  n (" + fmt(n[0]) + ", " +
                fmt(n[1]) + ", " + fmt(n[2]) + ")  range " + fmt(d.rangeMm, 0) + " mm",
            "green: CAD edges, red: docking normal, yellow/cyan: docking x/y" };
        if (!est.reliable) lines.push_back("NOT RELIABLE: only " + fmt(100.0 * est.inBox, 0) + " % of the points inside the box");
        std::filesystem::create_directories(outDir);
        cv::imwrite(outDir + "/" + name + "_pose.png", drawOverlay(left, right, in, est, model, cam, lines));
        writeJson(outDir + "/" + name + "_pose.json", std::filesystem::path(leftPath).filename().string(),
                  std::filesystem::path(rightPath).filename().string(), in, est, model, p);
        std::cout << "     saved " << name << "_pose.png / _pose.json in " << outDir << "  (corners+matching " << fmt(in.tStereo, 1)
                  << " s, hypotheses " << fmt(est.tHypotheses, 1) << " s, ranking " << fmt(est.tRanking, 1) << " s, refinement "
                  << fmt(est.tRefinement, 1) << " s, uncertainty " << fmt(est.tUncertainty, 1) << " s)\n";
        return est;
    }

    // ============================================================================ a range of pairs

    int runCubeSat(const std::string& dataDir, const std::string& outDir, int first, int last, const CubeSatParams& p) {
        const auto t0 = std::chrono::steady_clock::now();
        CubeSatModel model;
        std::string error;
        if (!buildCubeSatModel(p.stlPath, model, &error)) {
            std::cerr << "runCubeSat: " << error << "\n";
            return 1;
        }
        std::cout << "model: " << p.stlPath << ", " << model.edgePts.size() << " edge samples, " << model.surface.size()
                  << " surface samples (" << fmt(secondsSince(t0), 1) << " s)\n";
        std::filesystem::create_directories(outDir);

        std::ostringstream table;
        table << "CubeSat pose summary (left IR camera frame, mm). margin = best / second best hypothesis score.\n"
              << "pair | docking point (mm) | docking normal | range (mm) | approach angle (deg) | margin | plates seen\n"
              << "A row marked NOT RELIABLE has fewer than " << fmt(100.0 * p.minInBox, 0) << " % of its stereo points inside the fitted box.\n";
        int found = 0;
        for (int k = first; k <= last; ++k) {
            char num[16];
            std::snprintf(num, sizeof(num), "%03d", k);
            const std::string name = "left_" + std::string(num);
            const CubeSatEstimate est = runCubeSatPair(dataDir + "/left_" + num + ".png", dataDir + "/right_" + num + ".png",
                                                       model, p, outDir, name);
            table << num << "  | ";
            if (!est.valid) {
                table << "no pose: " << est.message << "\n";
                continue;
            }
            ++found;
            const DockingInfo& d = est.dock;
            const cv::Vec3d n = col(d.R, 2);
            table << "(" << fmt(d.point[0], 1) << ", " << fmt(d.point[1], 1) << ", " << fmt(d.point[2], 1) << ") | (" << fmt(n[0], 3)
                  << ", " << fmt(n[1], 3) << ", " << fmt(n[2], 3) << ") | " << fmt(d.rangeMm, 0) << " | " << fmt(d.approachAngleDeg, 0)
                  << (d.facingCos > 0 ? "" : " (turned away)") << " | " << fmt(est.margin) << " | "
                  << faceList(model, est.faces, false) << (est.reliable ? "" : " | NOT RELIABLE") << "\n";
        }
        std::cout << "\n" << table.str() << "\ndone in " << fmt(secondsSince(t0), 0) << " s\n";
        std::ofstream(outDir + "/cubesat_summary.txt") << table.str();
        return found > 0 ? 0 : 1;
    }

}  // namespace pe
