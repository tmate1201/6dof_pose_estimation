#include "CubeSatPose.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

#include "CubePose.hpp"   // skew, rodrigues, nearestRotation, solve6, col, vec

namespace pe {

    namespace {

        const double kPi = 3.14159265358979323846;
        const double kInf = std::numeric_limits<double>::infinity();

        inline double deg(double rad) { return rad * 180.0 / kPi; }
        inline double clamp(double v, double lo, double hi) { return std::min(std::max(v, lo), hi); }

        // y = R x for plain arrays (R row by row, as in cv::Matx33d::val)
        inline void rot3(const double* R, const double* x, double* y) {
            y[0] = R[0] * x[0] + R[1] * x[1] + R[2] * x[2];
            y[1] = R[3] * x[0] + R[4] * x[1] + R[5] * x[2];
            y[2] = R[6] * x[0] + R[7] * x[1] + R[8] * x[2];
        }

        // Read-only access to a CV_64F image without a function call per pixel
        struct View {
            const double* p;
            int rows, cols;
            size_t stride;       // doubles per row
            explicit View(const cv::Mat& m) : p(m.ptr<double>(0)), rows(m.rows), cols(m.cols), stride(m.step1()) {}
            double at(int y, int x) const { return p[static_cast<size_t>(y) * stride + x]; }
        };

        inline double bilin(const View& im, double u, double v) {
            u = clamp(u, 0.0, im.cols - 1.001);
            v = clamp(v, 0.0, im.rows - 1.001);
            const int u0 = static_cast<int>(u), v0 = static_cast<int>(v);      // u, v >= 0: same as floor
            const double a = u - u0, b = v - v0;
            const double* q = im.p + static_cast<size_t>(v0) * im.stride + u0;
            return (1 - a) * (1 - b) * q[0] + a * (1 - b) * q[1] + (1 - a) * b * q[im.stride] + a * b * q[im.stride + 1];
        }

        // Percentile with linear interpolation between the two neighbouring ranks (NumPy's default)
        double percentile(std::vector<double>& v, double p) {
            if (v.empty()) return 0.0;
            const double pos = p / 100.0 * (v.size() - 1);
            const size_t lo = static_cast<size_t>(std::floor(pos));
            double* p0 = v.data();                               // plain pointers: fast in Debug builds too
            double* p1 = p0 + v.size();
            std::nth_element(p0, p0 + lo, p1);
            const double a = p0[lo];
            const double b = lo + 1 < v.size() ? *std::min_element(p0 + lo + 1, p1) : a;
            return a + (pos - lo) * (b - a);
        }

        // Projection p of the point X (camera frame, mm) into the camera shifted by `shift` along x,
        // and the unit 2D normal n of the projected edge direction D
        inline void edge2d(const double* X, const double* D, const CameraParams& cam, double shift, double* p, double* n) {
            const double x = X[0] - shift;
            p[0] = cam.fx * x / X[2] + cam.cx;
            p[1] = cam.fy * X[1] / X[2] + cam.cy;
            const double qu = cam.fx * (x + D[0]) / (X[2] + D[2]) + cam.cx;
            const double qv = cam.fy * (X[1] + D[1]) / (X[2] + D[2]) + cam.cy;
            double du = qu - p[0], dv = qv - p[1];
            const double len = std::sqrt(du * du + dv * dv) + 1e-12;
            du /= len;
            dv /= len;
            n[0] = -dv;
            n[1] = du;
        }

        // Normal equations H dx = g of a weighted least-squares problem with 6 unknowns
        struct NormalEq {
            double H[36];
            double g[6];
            NormalEq() {
                std::fill(H, H + 36, 0.0);
                std::fill(g, g + 6, 0.0);
            }
            // adds w * J^T J to H and gFactor * J^T to g
            void add(const cv::Vec6d& J, double w, double gFactor) {
                for (int a = 0; a < 6; ++a) {
                    g[a] += gFactor * J.val[a];
                    const double wa = w * J.val[a];
                    for (int b = 0; b < 6; ++b) H[a * 6 + b] += wa * J.val[b];
                }
            }
            cv::Matx66d matrix() const {
                cv::Matx66d M;
                for (int i = 0; i < 36; ++i) M.val[i] = H[i];
                return M;
            }
            cv::Vec6d rhs() const { return cv::Vec6d(g[0], g[1], g[2], g[3], g[4], g[5]); }
        };

        bool invert6(const cv::Matx66d& H, cv::Matx66d& Hi) {
            for (int c = 0; c < 6; ++c) {
                cv::Vec6d e(0, 0, 0, 0, 0, 0), x(0, 0, 0, 0, 0, 0);
                e[c] = 1.0;
                if (!solve6(H, e, x)) return false;
                for (int r = 0; r < 6; ++r) Hi(r, c) = x[r];
            }
            return true;
        }

        // Eigenvalues of a symmetric 3x3 matrix by Jacobi rotations
        void eigenvaluesSym3(const cv::Matx33d& M, double ev[3]) {
            double a[3][3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) a[i][j] = 0.5 * (M(i, j) + M(j, i));
            for (int sweep = 0; sweep < 50; ++sweep) {
                const double off = std::abs(a[0][1]) + std::abs(a[0][2]) + std::abs(a[1][2]);
                const double diag = std::abs(a[0][0]) + std::abs(a[1][1]) + std::abs(a[2][2]);
                if (off <= 1e-15 * diag || off == 0.0) break;
                for (int p = 0; p < 2; ++p)
                    for (int q = p + 1; q < 3; ++q) {
                        if (a[p][q] == 0.0) continue;
                        // rotation in the (p, q) plane that makes a[p][q] zero
                        const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                        for (int k = 0; k < 3; ++k) {
                            const double x = a[k][p], y = a[k][q];
                            a[k][p] = c * x - s * y;
                            a[k][q] = s * x + c * y;
                        }
                        for (int k = 0; k < 3; ++k) {
                            const double x = a[p][k], y = a[q][k];
                            a[p][k] = c * x - s * y;
                            a[q][k] = s * x + c * y;
                        }
                    }
            }
            for (int i = 0; i < 3; ++i) ev[i] = a[i][i];
        }

        // A C A^T for a 3x6 matrix A
        cv::Matx33d sandwich36(const double A[3][6], const cv::Matx66d& C) {
            cv::Matx33d out = cv::Matx33d::zeros();
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < 6; ++k)
                        for (int l = 0; l < 6; ++l) s += A[i][k] * C(k, l) * A[j][l];
                    out(i, j) = s;
                }
            return out;
        }

        // Boolean image of the projected CAD edge samples `list` (3 sub-samples per sample -> about 1 px)
        Mask renderEdges(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam, int rows, int cols,
                         double shift, const std::vector<int>& list) {
            Mask m(rows, cols);
            const double* R = pose.R.val;
            for (int e : list) {
                const double third = model.edgeLen[e] / 3.0;
                for (int k = -1; k <= 1; ++k) {
                    double x[3], X[3];
                    for (int c = 0; c < 3; ++c) x[c] = model.edgePts[e].val[c] + k * third * model.edgeDir[e].val[c];
                    rot3(R, x, X);
                    X[0] += pose.t.val[0] - shift;
                    X[1] += pose.t.val[1];
                    X[2] += pose.t.val[2];
                    if (X[2] <= 0) continue;
                    const double u = std::nearbyint(cam.fx * X[0] / X[2] + cam.cx);
                    const double v = std::nearbyint(cam.fy * X[1] / X[2] + cam.cy);
                    if (u >= 0 && u < cols && v >= 0 && v < rows) m.at(static_cast<int>(v), static_cast<int>(u)) = 1;
                }
            }
            return m;
        }

        // Cells (cell x cell px) covered by the CAD body: the surface samples splatted on a coarse grid
        Mask silhouetteCells(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam, int rows, int cols,
                             double shift, int cell) {
            Mask m(rows / cell + 1, cols / cell + 1);
            const double* R = pose.R.val;
            for (const cv::Vec3d& s : model.surface) {
                double X[3];
                rot3(R, s.val, X);
                X[0] += pose.t.val[0] - shift;
                X[1] += pose.t.val[1];
                X[2] += pose.t.val[2];
                if (X[2] <= 0) continue;
                const double u = std::floor((cam.fx * X[0] / X[2] + cam.cx) / cell);
                const double v = std::floor((cam.fy * X[1] / X[2] + cam.cy) / cell);
                if (u >= 0 && u < m.cols && v >= 0 && v < m.rows) m.at(static_cast<int>(v), static_cast<int>(u)) = 1;
            }
            return m;
        }

        // Euclidean distance (px) to the nearest set pixel inside the window (u0, v0, w, h) of the mask,
        // truncated at rmax. Two separable passes: 1) distance inside every row,
        // 2) min over the rows above / below of sqrt(rowDist^2 + dy^2).
        std::vector<double> distanceTransform(const Mask& mask, int u0, int v0, int w, int h, int rmax = 8) {
            const double none = 1e6;
            std::vector<double> rowDist2(static_cast<size_t>(w) * h), result(rowDist2.size());
            double* d2 = rowDist2.data();
            double* out = result.data();
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    double d = none;
                    if (mask.at(v0 + y, u0 + x)) d = 0.0;
                    else
                        for (int s = 1; s <= rmax; ++s)
                            if ((x - s >= 0 && mask.at(v0 + y, u0 + x - s)) || (x + s < w && mask.at(v0 + y, u0 + x + s))) {
                                d = s;
                                break;
                            }
                    d2[static_cast<size_t>(y) * w + x] = d * d;
                }
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    double best = d2[static_cast<size_t>(y) * w + x];
                    for (int s = 1; s <= rmax; ++s) {
                        if (y - s >= 0) best = std::min(best, d2[static_cast<size_t>(y - s) * w + x] + s * s);
                        if (y + s < h) best = std::min(best, d2[static_cast<size_t>(y + s) * w + x] + s * s);
                    }
                    out[static_cast<size_t>(y) * w + x] = std::sqrt(std::min(best, static_cast<double>(rmax * rmax)));
                }
            return result;
        }

    }  // namespace

    // ============================================================================ images

    cv::Mat conv1d(const cv::Mat& img, const std::vector<double>& k, int axis) {
        CV_Assert(img.type() == CV_64F);
        const int n = static_cast<int>(k.size()), r = n / 2, H = img.rows, W = img.cols;
        const double* kp = k.data();
        cv::Mat out(H, W, CV_64F);
        if (axis == 1) {                                         // along the rows
            std::vector<double> padded(W + 2 * r);
            double* pad = padded.data();
            for (int y = 0; y < H; ++y) {
                const double* s = img.ptr<double>(y);
                for (int x = 0; x < W + 2 * r; ++x) pad[x] = s[std::min(std::max(x - r, 0), W - 1)];
                double* o = out.ptr<double>(y);
                for (int x = 0; x < W; ++x) {
                    double sum = 0.0;
                    for (int i = 0; i < n; ++i) sum += kp[i] * pad[x + i];
                    o[x] = sum;
                }
            }
        } else {                                                 // down the columns
            for (int y = 0; y < H; ++y) {
                double* o = out.ptr<double>(y);
                std::fill(o, o + W, 0.0);
                for (int i = 0; i < n; ++i) {
                    const double* s = img.ptr<double>(std::min(std::max(y + i - r, 0), H - 1));
                    const double w = kp[i];
                    for (int x = 0; x < W; ++x) o[x] += w * s[x];
                }
            }
        }
        return out;
    }

    cv::Mat gaussSmooth(const cv::Mat& img, double sigma) {
        const int r = static_cast<int>(std::ceil(3.0 * sigma));
        std::vector<double> k(2 * r + 1);
        double sum = 0.0;
        for (int i = -r; i <= r; ++i) sum += k[i + r] = std::exp(-(i * i) / (2.0 * sigma * sigma));
        for (double& v : k) v /= sum;
        return conv1d(conv1d(img, k, 0), k, 1);
    }

    GradImage gradientImage(const cv::Mat& gray, double sigma) {
        const std::vector<double> smooth = { 0.25, 0.5, 0.25 }, diff = { 0.5, 0.0, -0.5 };
        const cv::Mat g = gaussSmooth(gray, sigma);
        GradImage out;
        out.gx = conv1d(conv1d(g, smooth, 0), diff, 1);
        out.gy = conv1d(conv1d(g, smooth, 1), diff, 0);

        std::vector<double> mag;
        mag.reserve(static_cast<size_t>(gray.rows) * gray.cols);
        for (int y = 0; y < gray.rows; ++y) {
            const double* gx = out.gx.ptr<double>(y);
            const double* gy = out.gy.ptr<double>(y);
            for (int x = 0; x < gray.cols; ++x) mag.push_back(std::sqrt(gx[x] * gx[x] + gy[x] * gy[x]));
        }
        out.scale = percentile(mag, 99.0) + 1e-9;
        return out;
    }

    double bilinear(const cv::Mat& img, double u, double v) { return bilin(View(img), u, v); }

    Mask edgeMap(const GradImage& g, double lo) {
        const int H = g.gx.rows, W = g.gx.cols;
        cv::Mat mag(H, W, CV_64F);
        for (int y = 0; y < H; ++y) {
            const double* gx = g.gx.ptr<double>(y);
            const double* gy = g.gy.ptr<double>(y);
            double* m = mag.ptr<double>(y);
            for (int x = 0; x < W; ++x) m[x] = std::sqrt(gx[x] * gx[x] + gy[x] * gy[x]);
        }
        const View vm(mag), vx(g.gx), vy(g.gy);
        Mask out(H, W);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const double m = vm.at(y, x);
                if (m <= lo * g.scale) continue;
                const double nx = vx.at(y, x) / (m + 1e-9), ny = vy.at(y, x) / (m + 1e-9);
                // a maximum of |g| along the gradient direction
                if (m >= bilin(vm, x + nx, y + ny) && m > bilin(vm, x - nx, y - ny)) out.at(y, x) = 1;
            }
        return out;
    }

    // ============================================================================ step 5: plates

    cv::Matx33d frameFromNormals(const std::vector<cv::Vec3d>& normals) {
        const cv::Vec3d n0 = normals[0], n1 = normals[1];
        const cv::Vec3d n2 = normals.size() >= 3 ? normals[2] : n0.cross(n1);
        const cv::Matx33d N(n0[0], n1[0], n2[0],
                            n0[1], n1[1], n2[1],
                            n0[2], n1[2], n2[2]);
        return nearestRotation(N);
    }

    SatPose hypothesisPose(const std::vector<cv::Point3d>& P, const std::vector<int>& label, const cv::Matx33d& A,
                           const cv::Matx33d& G, const CubeSatModel& model, int nFaces, std::vector<int>& faces) {
        SatPose pose;
        pose.R = A * G;
        pose.t = cv::Vec3d(0, 0, 0);
        faces.clear();
        for (int i = 0; i < 3; ++i) {
            const cv::Vec3d a = col(A, i);
            // m = G^T e_i = row i of G: the signed model axis that the fitted axis i stands for
            int axis = 0;
            for (int c = 0; c < 3; ++c)
                if (std::abs(G(i, c)) > 0.5) axis = c;
            const int index = faceIndex(axis, G(i, axis) > 0 ? 1 : -1);
            const SatFace& f = model.faces[index];

            if (i < nFaces) {                                    // measured plate: its centroid fixes t along a
                faces.push_back(index);
                cv::Vec3d mean(0, 0, 0);
                int n = 0;
                for (size_t j = 0; j < P.size(); ++j)
                    if (label[j] == i) { mean += vec(P[j]); ++n; }
                if (n > 0) pose.t += a * (a.dot(mean / n) - f.offset);
            } else {                                             // unseen axis: window holding the most points
                const double h = model.half[axis];
                std::vector<double> x;
                x.reserve(P.size());
                for (const cv::Point3d& p : P) x.push_back(a.dot(vec(p)));
                std::sort(x.begin(), x.end());
                long best = 0;
                double sum = 0.0;
                int nBest = 0;
                for (size_t s = 0; s < x.size(); ++s) {
                    const long count = static_cast<long>(std::upper_bound(x.begin(), x.end(), x[s] + 2.0 * h) -
                                                         std::lower_bound(x.begin(), x.end(), x[s]));
                    if (count > best) { best = count; sum = x[s]; nBest = 1; }
                    else if (count == best) { sum += x[s]; ++nBest; }
                }
                if (nBest > 0) pose.t += a * (sum / nBest + h);   // window start + half the body
            }
        }
        return pose;
    }

    void refinePlanesLM(const std::vector<cv::Point3d>& P, const std::vector<int>& label, SatPose& pose,
                        const CubeSatModel& model, const std::vector<int>& faces, int iters, double huber) {
        std::vector<int> idx;
        for (size_t i = 0; i < P.size(); ++i)
            if (label[i] >= 0 && label[i] < static_cast<int>(faces.size())) idx.push_back(static_cast<int>(i));
        if (idx.size() < 6) return;

        auto plateResiduals = [&](const SatPose& q, std::vector<double>& r) {
            r.resize(idx.size());
            for (size_t j = 0; j < idx.size(); ++j) {
                const SatFace& f = model.faces[faces[label[idx[j]]]];
                r[j] = (vec(P[idx[j]]) - q.t).dot(q.R * f.normal) - f.offset;
            }
        };

        std::vector<double> r, r2, w(idx.size());
        plateResiduals(pose, r);
        double lambda = 1e-3;
        for (int it = 0; it < iters; ++it) {
            // normal equations with Huber weights: H = sum w J^T J, g = sum w J^T r
            NormalEq ne;
            double cost = 0.0;
            for (size_t j = 0; j < idx.size(); ++j) {
                const SatFace& f = model.faces[faces[label[idx[j]]]];
                const cv::Vec3d a = pose.R * f.normal;                       // plate normal in the camera frame
                const cv::Vec3d jw = a.cross(vec(P[idx[j]]) - pose.t);       // d r / d w
                w[j] = std::abs(r[j]) < huber ? 1.0 : huber / std::abs(r[j]);
                ne.add(cv::Vec6d(jw[0], jw[1], jw[2], -a[0], -a[1], -a[2]), w[j], w[j] * r[j]);
                cost += w[j] * r[j] * r[j];
            }
            const cv::Matx66d H = ne.matrix();
            const cv::Vec6d g = ne.rhs();

            // damped step; grow lambda until the step lowers the cost
            cv::Vec6d dx(0, 0, 0, 0, 0, 0);
            while (true) {
                cv::Matx66d Hd = H;
                for (int j = 0; j < 6; ++j) Hd(j, j) += lambda * (H(j, j) + 1e-9);
                if (solve6(Hd, -g, dx)) {
                    SatPose cand;
                    cand.R = rodrigues(cv::Vec3d(dx[0], dx[1], dx[2])) * pose.R;
                    cand.t = pose.t + cv::Vec3d(dx[3], dx[4], dx[5]);
                    plateResiduals(cand, r2);
                    double cost2 = 0.0;
                    for (size_t j = 0; j < idx.size(); ++j) cost2 += w[j] * r2[j] * r2[j];   // same weights
                    if (cost2 < cost) {
                        pose = cand;
                        r = r2;
                        lambda *= 0.3;
                        break;
                    }
                }
                lambda *= 10.0;
                if (lambda > 1e6) break;
            }
            if (lambda > 1e6 || cv::norm(dx) < 1e-8) break;
        }
    }

    std::vector<int> assignPoints(const std::vector<cv::Point3d>& P, const SatPose& pose, const CubeSatModel& model,
                                  const std::vector<int>& faces, double* inBox, double tol, double margin) {
        std::vector<int> label(P.size(), -1);
        const cv::Matx33d Rt = pose.R.t();
        int inside = 0;
        for (size_t i = 0; i < P.size(); ++i) {
            const cv::Vec3d X = Rt * (vec(P[i]) - pose.t);                   // model coordinates
            double best = kInf;
            for (size_t k = 0; k < faces.size(); ++k) {
                const SatFace& f = model.faces[faces[k]];
                const double d = std::abs(X[f.axis] * f.sign - f.offset);    // distance from the plate
                bool inRect = true;
                for (int j = 0; j < 3; ++j)
                    if (j != f.axis && std::abs(X[j]) > model.half[j] + margin) inRect = false;
                if (inRect && d < tol && d < best) { best = d; label[i] = static_cast<int>(k); }
            }
            if (std::abs(X[0]) <= model.half[0] + margin && std::abs(X[1]) <= model.half[1] + margin &&
                std::abs(X[2]) <= model.half[2] + margin) ++inside;
        }
        if (inBox) *inBox = P.empty() ? 0.0 : static_cast<double>(inside) / P.size();
        return label;
    }

    // ============================================================================ CAD edges

    std::vector<int> visibleEdges(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam,
                                  int rows, int cols, double shift, bool slopeTolerance) {
        const double tol = slopeTolerance ? 2.5 : 3.0, cellMm = 2.0, maxTol = 12.0;
        const double* R = pose.R.val;
        const double t[3] = { pose.t.val[0] - shift, pose.t.val[1], pose.t.val[2] };

        // 1. the CAD surface samples in the camera frame; cell size of the z-buffer: about cellMm on the object
        const size_t ns = model.surface.size();
        const cv::Vec3d* surface = model.surface.data();        // plain pointers in the loops over all samples
        std::vector<double> points(3 * ns), depth(ns);
        double* S = points.data();
        for (size_t i = 0; i < ns; ++i) {
            double* X = S + 3 * i;
            rot3(R, surface[i].val, X);
            X[0] += t[0];
            X[1] += t[1];
            X[2] += t[2];
            depth.data()[i] = X[2];
        }
        std::vector<int> vis;
        if (ns == 0) return vis;
        const double z0 = median(depth);
        if (!(z0 > 0)) return vis;                                           // the body is behind the camera
        const int cell = std::max(1, static_cast<int>(std::nearbyint(cellMm * cam.fx / z0)));
        const int Hc = rows / cell + 1, Wc = cols / cell + 1;

        // 2. z-buffer: nearest surface depth in every cell
        std::vector<double> buffer(static_cast<size_t>(Hc) * Wc, kInf);
        double* zb = buffer.data();
        for (size_t i = 0; i < ns; ++i) {
            const double* X = S + 3 * i;
            if (X[2] <= 0) continue;
            const double gu = std::floor((cam.fx * X[0] / X[2] + cam.cx) / cell);
            const double gv = std::floor((cam.fy * X[1] / X[2] + cam.cy) / cell);
            if (gu < 0 || gu >= Wc || gv < 0 || gv >= Hc) continue;
            double& z = zb[static_cast<size_t>(gv) * Wc + static_cast<size_t>(gu)];
            if (X[2] < z) z = X[2];
        }

        // 3. edge samples: facing the camera, inside the image, not deeper than the buffer + tolerance
        auto slope = [](const double* N) {                                   // depth change per mm sideways
            return std::sqrt(N[0] * N[0] + N[1] * N[1]) / std::max(std::abs(N[2]), 0.05);
        };
        const cv::Vec3d* edgePts = model.edgePts.data();
        const cv::Vec3d* edgeNrm1 = model.edgeNrm1.data();
        const cv::Vec3d* edgeNrm2 = model.edgeNrm2.data();
        for (size_t e = 0; e < model.edgePts.size(); ++e) {
            double E[3], N1[3], N2[3];
            rot3(R, edgePts[e].val, E);
            E[0] += t[0];
            E[1] += t[1];
            E[2] += t[2];
            rot3(R, edgeNrm1[e].val, N1);
            rot3(R, edgeNrm2[e].val, N2);
            const bool f1 = N1[0] * E[0] + N1[1] * E[1] + N1[2] * E[2] < 0;
            const bool f2 = N2[0] * E[0] + N2[1] * E[1] + N2[2] * E[2] < 0;
            if (!(f1 || f2) || E[2] <= 0) continue;
            const double u = cam.fx * E[0] / E[2] + cam.cx, v = cam.fy * E[1] / E[2] + cam.cy;
            if (!(u >= 2 && u < cols - 2 && v >= 2 && v < rows - 2)) continue;
            double tolE = tol;
            if (slopeTolerance) tolE = std::min(tol + cellMm * std::max(f1 ? slope(N1) : 0.0, f2 ? slope(N2) : 0.0), maxTol);
            const size_t cellIndex = static_cast<size_t>(std::floor(v / cell)) * Wc + static_cast<size_t>(std::floor(u / cell));
            if (E[2] <= zb[cellIndex] + tolE) vis.push_back(static_cast<int>(e));
        }
        return vis;
    }

    double edgeScore(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam, const GradPair& grads,
                     const std::vector<int>& vis) {
        if (vis.size() < 30) return 0.0;
        const double* R = pose.R.val;
        double sum = 0.0;
        for (int ci = 0; ci < 2; ++ci) {
            const double shift = ci == 0 ? 0.0 : cam.baseline;
            const View gx(grads[ci].gx), gy(grads[ci].gy);
            for (int e : vis) {
                double X[3], D[3], p[2], n[2];
                rot3(R, model.edgePts[e].val, X);
                for (int c = 0; c < 3; ++c) X[c] += pose.t.val[c];
                rot3(R, model.edgeDir[e].val, D);
                edge2d(X, D, cam, shift, p, n);
                const double a = bilin(gx, p[0], p[1]), b = bilin(gy, p[0], p[1]);
                const double mag = std::sqrt(a * a + b * b);
                sum += std::min(mag / grads[ci].scale, 1.0) * std::abs(a * n[0] + b * n[1]) / (mag + 1e-9);
            }
        }
        return sum / (2.0 * vis.size());
    }

    EdgeObs edgeObservations(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam,
                             const GradImage& g, int camIndex, int rangePx) {
        const double minResp = 0.25, minCos = 0.8;
        const int rows = g.gx.rows, cols = g.gx.cols;
        EdgeObs out;
        out.cam = camIndex;
        out.shift = camIndex == 0 ? 0.0 : cam.baseline;

        const std::vector<int> vis = visibleEdges(pose, model, cam, rows, cols, out.shift, true);
        const View gx(g.gx), gy(g.gy);
        const double* R = pose.R.val;

        // search positions s = -range .. +range in 0.5 px steps, and the distance weight of each
        const int ns = 4 * rangePx + 1;
        std::vector<double> work(5 * ns);
        double* s = work.data();                                 // offsets along the normal (px)
        double* prior = s + ns;                                  // distance weight
        double* resp = prior + ns;                               // response |g . n|
        double* ax = resp + ns;                                  // gradient at every position
        double* ay = ax + ns;
        for (int k = 0; k < ns; ++k) {
            s[k] = -rangePx + 0.5 * k;
            prior[k] = std::exp(-0.5 * (s[k] / (0.5 * rangePx)) * (s[k] / (0.5 * rangePx)));
        }

        for (int e : vis) {
            double X[3], D[3], p[2], n[2];
            rot3(R, model.edgePts[e].val, X);
            for (int c = 0; c < 3; ++c) X[c] += pose.t.val[c];
            rot3(R, model.edgeDir[e].val, D);
            edge2d(X, D, cam, out.shift, p, n);
            if (!(p[0] > 3 && p[0] < cols - 4 && p[1] > 3 && p[1] < rows - 4)) continue;

            for (int k = 0; k < ns; ++k) {
                const double u = p[0] + s[k] * n[0], v = p[1] + s[k] * n[1];
                ax[k] = bilin(gx, u, v);
                ay[k] = bilin(gy, u, v);
                resp[k] = std::abs(ax[k] * n[0] + ay[k] * n[1]);
            }
            // the best local maximum of the response, nearer ones preferred
            int i = 0;
            double best = 0.0;
            for (int k = 1; k < ns - 1; ++k) {
                if (!(resp[k] >= resp[k - 1] && resp[k] > resp[k + 1])) continue;
                const double score = resp[k] * prior[k];
                if (score > best) { best = score; i = k; }
            }
            if (i == 0) continue;                                            // no local maximum on the line
            const double mag = std::sqrt(ax[i] * ax[i] + ay[i] * ay[i]) + 1e-9;
            if (!(resp[i] > minResp * g.scale && resp[i] / mag > minCos)) continue;

            // sub-pixel: top of the parabola through the maximum and its two neighbours
            const double a = resp[i - 1], b = resp[i], c = resp[i + 1];
            const double den = a - 2.0 * b + c;
            const double off = den < 0 ? 0.5 * (a - c) / den : 0.0;
            const double d = s[i] + 0.5 * clamp(off, -1.0, 1.0);            // 0.5 px per step

            out.idx.push_back(e);
            out.n.push_back(cv::Point2d(n[0], n[1]));
            out.q.push_back(cv::Point2d(p[0] + d * n[0], p[1] + d * n[1]));
        }
        return out;
    }

    void edgeResiduals(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam,
                       const std::vector<EdgeObs>& obs, std::vector<double>& r, std::vector<cv::Vec6d>* J) {
        r.clear();
        if (J) J->clear();
        const double* R = pose.R.val;
        for (const EdgeObs& o : obs)
            for (size_t j = 0; j < o.idx.size(); ++j) {
                double Rx[3];
                rot3(R, model.edgePts[o.idx[j]].val, Rx);
                const double X = Rx[0] + pose.t.val[0] - o.shift, Y = Rx[1] + pose.t.val[1], Z = Rx[2] + pose.t.val[2];
                const double iz = 1.0 / Z;
                const double nx = o.n[j].x, ny = o.n[j].y;
                r.push_back((o.q[j].x - (cam.fx * X * iz + cam.cx)) * nx + (o.q[j].y - (cam.fy * Y * iz + cam.cy)) * ny);
                if (J) {
                    const double a[3] = { cam.fx * iz * nx, cam.fy * iz * ny, -(cam.fx * X * nx + cam.fy * Y * ny) * iz * iz };
                    J->push_back(cv::Vec6d(Rx[1] * a[2] - Rx[2] * a[1], Rx[2] * a[0] - Rx[0] * a[2], Rx[0] * a[1] - Rx[1] * a[0],
                                           a[0], a[1], a[2]));
                }
            }
    }

    // ============================================================================ stereo points

    SurfObs surfaceObservations(const std::vector<cv::Point3d>& P, const SatPose& pose, const CubeSatModel& model, double maxD) {
        SurfObs out;
        const VoxelGrid& g = model.vox;
        if (g.order.empty()) return out;
        const cv::Matx33d Rt = pose.R.t();
        for (size_t i = 0; i < P.size(); ++i) {
            const cv::Vec3d X = Rt * (vec(P[i]) - pose.t);       // the point in the model frame
            const cv::Vec3d view = Rt * vec(P[i]);               // viewing direction camera -> point, model frame
            int ijk[3];
            for (int c = 0; c < 3; ++c) ijk[c] = static_cast<int>(std::floor((X[c] - g.lo[c]) / g.size));

            int bestS = -1;
            double bestD2 = kInf;
            for (int di = -1; di <= 1; ++di)
                for (int dj = -1; dj <= 1; ++dj) {
                    const int a0 = ijk[0] + di, a1 = ijk[1] + dj;
                    if (a0 < 0 || a1 < 0 || a0 >= g.dims[0] || a1 >= g.dims[1]) continue;
                    // the three voxels along z are neighbours in `order`
                    const int base = (a0 * g.dims[1] + a1) * g.dims[2];
                    const int k0 = base + std::min(std::max(ijk[2] - 1, 0), g.dims[2] - 1);
                    const int k1 = base + std::min(std::max(ijk[2] + 1, 0), g.dims[2] - 1);
                    for (int q = g.start[k0]; q < g.start[k1 + 1]; ++q) {
                        const int s = g.order[q];
                        if (model.surfaceNrm[s].dot(view) >= 0) continue;    // never the back of a plate
                        const cv::Vec3d d = model.surface[s] - X;
                        const double d2 = d.dot(d);
                        if (d2 < bestD2) { bestD2 = d2; bestS = s; }
                    }
                }
            if (bestS >= 0 && std::sqrt(bestD2) < maxD) {
                out.pt.push_back(static_cast<int>(i));
                out.s.push_back(bestS);
            }
        }
        return out;
    }

    void surfaceResiduals(const std::vector<cv::Point3d>& P, const SatPose& pose, const CubeSatModel& model,
                          const SurfObs& obs, std::vector<double>& r, std::vector<cv::Vec6d>* J) {
        r.resize(obs.pt.size());
        if (J) J->resize(obs.pt.size());
        for (size_t j = 0; j < obs.pt.size(); ++j) {
            const cv::Vec3d Rs = pose.R * model.surface[obs.s[j]];
            const cv::Vec3d nc = pose.R * model.surfaceNrm[obs.s[j]];
            r[j] = (vec(P[obs.pt[j]]) - Rs - pose.t).dot(nc);    // > 0: the point lies in front of the CAD
            if (J) {
                const cv::Vec3d c = Rs.cross(nc);
                (*J)[j] = cv::Vec6d(-c[0], -c[1], -c[2], -nc[0], -nc[1], -nc[2]);
            }
        }
    }

    // ============================================================================ robust statistics

    double median(std::vector<double> v) {
        if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
        const size_t mid = v.size() / 2;
        double* p0 = v.data();                                   // plain pointers: fast in Debug builds too
        std::nth_element(p0, p0 + mid, p0 + v.size());
        const double hi = p0[mid];
        if (v.size() % 2 == 1) return hi;
        return 0.5 * (hi + *std::max_element(p0, p0 + mid));     // even count: mean of the two middle values
    }

    double madSigma(const std::vector<double>& r) {
        if (r.empty()) return std::numeric_limits<double>::quiet_NaN();
        const double m = median(r);
        std::vector<double> dev(r.size());
        for (size_t i = 0; i < r.size(); ++i) dev[i] = std::abs(r[i] - m);
        return 1.4826 * median(dev) + 1e-9;
    }

    double robustWeight(double r, double sigma, bool tukey) {
        if (!tukey) {
            const double a = std::abs(r) / (1.345 * sigma);
            return a <= 1.0 ? 1.0 : 1.0 / a;
        }
        const double a = std::abs(r) / (4.685 * sigma);
        return a <= 1.0 ? (1.0 - a * a) * (1.0 - a * a) : 0.0;
    }

    double robustCost(double r, double sigma, bool tukey) {
        if (!tukey) {
            const double k = 1.345 * sigma, a = std::abs(r);
            return a <= k ? 0.5 * r * r : k * (a - 0.5 * k);
        }
        const double c = 4.685 * sigma;
        const double a = std::min(std::abs(r) / c, 1.0);
        const double b = 1.0 - a * a;
        return c * c / 6.0 * (1.0 - b * b * b);
    }

    // ============================================================================ steps 6-7: refinement

    RefineStats refinePose(SatPose& pose, const CubeSatModel& model, const CameraParams& cam, const GradPair& grads,
                           const std::vector<cv::Point3d>* P, const RefineOptions& opt, std::vector<RefineStats>* history) {
        RefineStats stats;
        if (opt.schedule.empty()) return stats;
        const int nSched = static_cast<int>(opt.schedule.size());
        const bool usePoints = P != nullptr && P->size() >= 6;
        double lambda = 1e-3;

        std::vector<double> r, r2, rp, rp2, wLen;
        std::vector<cv::Vec6d> J, Jp;
        for (int it = 0; it < opt.maxIter; ++it) {
            const int rangePx = opt.schedule[std::min(it, nSched - 1)];
            const bool lastRange = it >= nSched - 1;             // the last scheduled range and its repetitions
            const bool tukey = lastRange && opt.finalTukey;

            // ---- correspondences for the current pose: CAD edge -> image edge, per camera
            std::vector<EdgeObs> obs;
            int nEdge = 0;
            for (int ci : opt.cams) {
                obs.push_back(edgeObservations(pose, model, cam, grads[ci], ci, rangePx));
                nEdge += static_cast<int>(obs.back().idx.size());
            }
            if (nEdge < 30) break;
            edgeResiduals(pose, model, cam, obs, r, &J);
            wLen.clear();
            for (const EdgeObs& o : obs)
                for (int e : o.idx) wLen.push_back(model.edgeLen[e]);

            // ---- normal equations of the edges: weights = edge length * robust weight / sigma^2
            const double sigE = std::max(madSigma(r), opt.minSigmaPx);
            NormalEq ne;
            double cost = 0.0;
            for (size_t i = 0; i < r.size(); ++i) {
                const double w = wLen[i] * robustWeight(r[i], sigE, tukey) / (sigE * sigE);
                ne.add(J[i], w, w * r[i]);                       // r(new) ~ r - J dx
                cost += wLen[i] * robustCost(r[i], sigE, tukey) / (sigE * sigE);
            }

            // ---- stereo points -> nearest CAD surface sample, weighted by their own scatter
            SurfObs sobs;
            double sigP = 0.0;
            bool havePoints = false;
            if (usePoints) {
                sobs = surfaceObservations(*P, pose, model, opt.maxD);
                if (sobs.pt.size() >= 6) {
                    havePoints = true;
                    surfaceResiduals(*P, pose, model, sobs, rp, &Jp);
                    sigP = std::max(madSigma(rp), opt.minSigmaMm);
                    for (size_t i = 0; i < rp.size(); ++i) {
                        const double w = robustWeight(rp[i], sigP, false) / (sigP * sigP);
                        ne.add(Jp[i], w, -w * rp[i]);            // r(new) ~ r + J dx
                        cost += robustCost(rp[i], sigP, false) / (sigP * sigP);
                    }
                }
            }
            const cv::Matx66d H = ne.matrix();
            const cv::Vec6d g = ne.rhs();

            // ---- one Levenberg-Marquardt step: accepted only if the cost of the SAME correspondences drops
            bool accepted = false;
            cv::Vec6d dx(0, 0, 0, 0, 0, 0);
            SatPose trial;
            double cost2 = cost;
            for (int k = 0; k < 8; ++k) {
                cv::Matx66d Hd = H;
                for (int j = 0; j < 6; ++j) Hd(j, j) += lambda * H(j, j) + 1e-12;
                if (solve6(Hd, g, dx)) {
                    trial.R = rodrigues(cv::Vec3d(dx[0], dx[1], dx[2])) * pose.R;
                    trial.t = pose.t + cv::Vec3d(dx[3], dx[4], dx[5]);
                    edgeResiduals(trial, model, cam, obs, r2);
                    cost2 = 0.0;
                    for (size_t i = 0; i < r2.size(); ++i) cost2 += wLen[i] * robustCost(r2[i], sigE, tukey) / (sigE * sigE);
                    if (havePoints) {
                        surfaceResiduals(*P, trial, model, sobs, rp2);
                        for (double v : rp2) cost2 += robustCost(v, sigP, false) / (sigP * sigP);
                    }
                    if (cost2 < cost) {
                        accepted = true;
                        lambda = std::max(lambda / 3.0, 1e-7);
                        break;
                    }
                }
                lambda = std::min(lambda * 10.0, 1e7);
            }
            if (accepted) pose = trial;

            std::vector<double> absR(r.size());
            for (size_t i = 0; i < r.size(); ++i) absR[i] = std::abs(r[i]);
            stats = RefineStats();
            stats.iter = it + 1;
            stats.nEdge = nEdge;
            for (const EdgeObs& o : obs) (o.cam == 0 ? stats.nEdgeLeft : stats.nEdgeRight) += static_cast<int>(o.idx.size());
            stats.medianAbsPx = median(absR);
            stats.sigmaEdgePx = sigE;
            stats.nPoints = havePoints ? static_cast<int>(rp.size()) : 0;
            stats.sigmaPointsMm = sigP;
            stats.cost = cost;
            stats.costAfter = accepted ? cost2 : cost;
            stats.lambda = lambda;
            stats.stepDeg = accepted ? deg(std::sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2])) : 0.0;
            stats.stepMm = accepted ? std::sqrt(dx[3] * dx[3] + dx[4] * dx[4] + dx[5] * dx[5]) : 0.0;
            stats.searchPx = rangePx;

            const bool done = (lastRange || opt.stopAny) && (!accepted || (stats.stepDeg < opt.tolDeg && stats.stepMm < opt.tolMm));
            if (done) stats.converged = true;
            if (history) history->push_back(stats);
            if (done) break;
        }
        return stats;
    }

    RefineStats refinePosePyramid(SatPose& pose, const CubeSatModel& model, const CameraParams& cam,
                                  const std::vector<GradPair>& pyramid, const std::vector<PyramidStage>& stages,
                                  const std::vector<cv::Point3d>* P, std::vector<RefineStats>* history) {
        RefineStats stats;
        for (size_t i = 0; i < stages.size() && i < pyramid.size(); ++i) {
            RefineOptions opt;
            opt.schedule.assign(stages[i].maxIter, stages[i].rangePx);       // constant search range
            opt.maxIter = stages[i].maxIter;
            opt.finalTukey = false;
            opt.stopAny = true;
            opt.tolDeg = 0.05;
            opt.tolMm = 0.05;
            // the association radius of the stereo points grows with the search range (4 .. 14 mm)
            opt.maxD = std::min(std::max(4.0, 0.45 * stages[i].rangePx), 14.0);
            stats = refinePose(pose, model, cam, pyramid[i], P, opt, history);
        }
        return stats;
    }

    void precisionRecall(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam, const GradPair& grads,
                         const std::array<Mask, 2>& edgeMaps, double& precision, double& recall) {
        const double tolPx = 2.0, tolOutlinePx = 3.0;
        const int cell = 3, pad = 12;
        double pn = 0.0, pd = 0.0, rn = 0.0, rd = 0.0;
        const double* R = pose.R.val;
        for (int ci = 0; ci < 2; ++ci) {
            const GradImage& g = grads[ci];
            const int rows = g.gx.rows, cols = g.gx.cols;
            const double shift = ci == 0 ? 0.0 : cam.baseline;
            const View gx(g.gx), gy(g.gy);

            // visible CAD edge samples of this camera, split into feature edges and box outline
            const std::vector<int> vis = visibleEdges(pose, model, cam, rows, cols, shift, true);
            std::vector<int> feat, outline;
            for (int e : vis) (model.feature[e] ? feat : outline).push_back(e);

            // precision: gradient support of the feature edges
            if (feat.size() >= 10)
                for (int e : feat) {
                    double X[3], D[3], p[2], n[2];
                    rot3(R, model.edgePts[e].val, X);
                    for (int c = 0; c < 3; ++c) X[c] += pose.t.val[c];
                    rot3(R, model.edgeDir[e].val, D);
                    edge2d(X, D, cam, shift, p, n);
                    const double a = bilin(gx, p[0], p[1]), b = bilin(gy, p[0], p[1]);
                    const double mag = std::sqrt(a * a + b * b);
                    const double s = std::min(mag / g.scale, 1.0) * std::abs(a * n[0] + b * n[1]) / (mag + 1e-9);
                    pn += model.edgeLen[e] * s;
                    pd += model.edgeLen[e];
                }

            // recall: image edges inside the silhouette that a CAD feature edge explains
            const Mask mf = renderEdges(pose, model, cam, rows, cols, shift, feat);
            const Mask mo = renderEdges(pose, model, cam, rows, cols, shift, outline);
            const Mask sil = silhouetteCells(pose, model, cam, rows, cols, shift, cell);
            int cy0 = sil.rows, cy1 = -1, cx0 = sil.cols, cx1 = -1;          // bounding box of the silhouette (cells)
            for (int y = 0; y * cell < rows; ++y)
                for (int x = 0; x * cell < cols; ++x)
                    if (sil.at(y, x)) {
                        cy0 = std::min(cy0, y);
                        cy1 = std::max(cy1, y);
                        cx0 = std::min(cx0, x);
                        cx1 = std::max(cx1, x);
                    }
            if (cy1 < 0) continue;
            const int vMin = cy0 * cell, vMax = std::min(cy1 * cell + cell - 1, rows - 1);
            const int uMin = cx0 * cell, uMax = std::min(cx1 * cell + cell - 1, cols - 1);
            const int v0 = std::max(vMin - pad, 0), v1 = std::min(vMax + pad, rows);   // window [v0, v1) x [u0, u1)
            const int u0 = std::max(uMin - pad, 0), u1 = std::min(uMax + pad, cols);
            const int w = u1 - u0, h = v1 - v0;
            const std::vector<double> dtf = distanceTransform(mf, u0, v0, w, h);
            const std::vector<double> dto = distanceTransform(mo, u0, v0, w, h);
            const Mask& em = edgeMaps[ci];
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const int v = v0 + y, u = u0 + x;
                    if (!em.at(v, u) || !sil.at(v / cell, u / cell)) continue;
                    if (!(dto[static_cast<size_t>(y) * w + x] > tolOutlinePx)) continue;   // on the box outline
                    const double a = gx.at(v, u), b = gy.at(v, u);
                    const double wgt = std::min(std::sqrt(a * a + b * b) / g.scale, 1.0);
                    if (dtf[static_cast<size_t>(y) * w + x] < tolPx) rn += wgt;
                    rd += wgt;
                }
        }
        precision = pn / std::max(pd, 1e-9);
        recall = rn / std::max(rd, 1e-9);
    }

    // ============================================================================ step 8: uncertainty

    PoseCov poseCovariance(const SatPose& pose, const CubeSatModel& model, const CameraParams& cam, const GradPair& grads,
                           const std::vector<cv::Point3d>* P, double blockMm, int rangePx) {
        PoseCov out;
        std::vector<EdgeObs> obs;
        for (int ci = 0; ci < 2; ++ci) obs.push_back(edgeObservations(pose, model, cam, grads[ci], ci, rangePx));
        std::vector<double> r;
        std::vector<cv::Vec6d> J;
        edgeResiduals(pose, model, cam, obs, r, &J);
        if (r.size() < 6) return out;
        const double sigE = std::max(madSigma(r), 0.3);

        // H = J^T W J as in refinePose, and the gradient contribution of every block
        NormalEq ne;
        std::map<long long, cv::Vec6d> blocks;
        size_t i = 0;
        for (const EdgeObs& o : obs)
            for (int e : o.idx) {
                const double w = model.edgeLen[e] * robustWeight(r[i], sigE, true) / (sigE * sigE);
                ne.add(J[i], w, 0.0);
                long long key = 0;                               // block = blockMm cube of the model + camera
                for (int c = 0; c < 3; ++c)
                    key = key * 1000 + static_cast<long long>(std::floor((model.edgePts[e][c] + 500.0) / blockMm));
                key = key * 2 + o.cam;
                auto it = blocks.find(key);
                if (it == blocks.end()) it = blocks.insert(std::make_pair(key, cv::Vec6d(0, 0, 0, 0, 0, 0))).first;
                it->second += J[i] * (w * r[i]);
                ++i;
            }
        cv::Matx66d M = cv::Matx66d::zeros();
        auto addOuter = [&M](const cv::Vec6d& gb) {
            for (int a = 0; a < 6; ++a)
                for (int b = 0; b < 6; ++b) M(a, b) += gb[a] * gb[b];
        };
        for (const auto& kv : blocks) addOuter(kv.second);
        int nb = static_cast<int>(blocks.size());

        out.nEdge = static_cast<int>(r.size());
        out.sigmaEdgePx = sigE;
        if (P != nullptr && P->size() >= 6) {
            const SurfObs sobs = surfaceObservations(*P, pose, model);
            if (sobs.pt.size() >= 6) {
                std::vector<double> rp;
                std::vector<cv::Vec6d> Jp;
                surfaceResiduals(*P, pose, model, sobs, rp, &Jp);
                const double sigP = std::max(madSigma(rp), 0.3);
                for (size_t j = 0; j < rp.size(); ++j) {
                    const double w = robustWeight(rp[j], sigP, false) / (sigP * sigP);
                    ne.add(Jp[j], w, 0.0);
                    addOuter(Jp[j] * (-w * rp[j]));              // every stereo point is its own block
                }
                nb += static_cast<int>(rp.size());
                out.nPoints = static_cast<int>(rp.size());
                out.sigmaPointsMm = sigP;
            }
        }
        cv::Matx66d Hi;
        if (!invert6(ne.matrix(), Hi)) return out;
        out.C = Hi * M * Hi * (static_cast<double>(nb) / std::max(nb - 6, 1));
        out.nBlocks = nb;
        out.valid = true;
        return out;
    }

    cv::Matx33d propagatePoint(const cv::Matx66d& C, const cv::Matx33d& R, const cv::Vec3d& xModel) {
        // X = exp(w) (R x) + t  ->  dX = -[R x]x dw + dt
        const cv::Matx33d S = skew(R * xModel);
        double A[3][6];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                A[i][j] = -S(i, j);
                A[i][j + 3] = i == j ? 1.0 : 0.0;
            }
        return sandwich36(A, C);
    }

    cv::Matx33d propagateDirection(const cv::Matx66d& C, const cv::Matx33d& R, const cv::Vec3d& dModel, double sigmaDeg[2]) {
        // n = exp(w) (R d)  ->  dn = -[R d]x dw. Rank 2: the direction can only tilt.
        const cv::Matx33d S = skew(R * dModel);
        double A[3][6];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                A[i][j] = -S(i, j);
                A[i][j + 3] = 0.0;
            }
        const cv::Matx33d Cn = sandwich36(A, C);
        double ev[3];
        eigenvaluesSym3(Cn, ev);
        std::sort(ev, ev + 3);
        sigmaDeg[0] = deg(std::sqrt(std::max(ev[2], 0.0)));     // largest
        sigmaDeg[1] = deg(std::sqrt(std::max(ev[1], 0.0)));
        return Cn;
    }

    // ============================================================================ step 9: docking frame

    DockingInfo dockingFrame(const SatPose& pose, const CubeSatModel& model) {
        const cv::Matx33d M(0.0, 0.0, -1.0,
                            1.0, 0.0, 0.0,
                            0.0, -1.0, 0.0);                     // columns: x_D, y_D, z_D in model axes
        DockingInfo d;
        d.R = pose.R * M;
        d.point = pose.R * model.dockPoint + pose.t;
        const cv::Vec3d& p = d.point;
        d.rangeMm = cv::norm(p);
        d.cameraInDock = d.R.t() * (-p);
        d.lateralOffsetMm = std::sqrt(d.cameraInDock[0] * d.cameraInDock[0] + d.cameraInDock[1] * d.cameraInDock[1]);
        d.bearingAzDeg = deg(std::atan2(p[0], p[2]));
        d.bearingElDeg = deg(std::atan2(-p[1], std::sqrt(p[0] * p[0] + p[2] * p[2])));
        d.approachAngleDeg = deg(std::acos(clamp(-d.R(2, 2), -1.0, 1.0)));
        d.facingCos = col(d.R, 2).dot(-p) / d.rangeMm;

        // attitude relative to the aligned one (x_D = x_cam, y_D = -y_cam, z_D = -z_cam)
        const cv::Matx33d Ra = d.R * cv::Matx33d(1.0, 0.0, 0.0,
                                                 0.0, -1.0, 0.0,
                                                 0.0, 0.0, -1.0);
        d.yawDeg = deg(std::atan2(Ra(0, 2), Ra(2, 2)));                      // about camera y
        d.pitchDeg = deg(-std::asin(clamp(Ra(1, 2), -1.0, 1.0)));            // about camera x
        d.rollDeg = deg(std::atan2(Ra(1, 0), Ra(1, 1)));                     // about the optical axis
        return d;
    }

    double rotAngleDeg(const cv::Matx33d& R) {
        return deg(std::acos(clamp((R(0, 0) + R(1, 1) + R(2, 2) - 1.0) / 2.0, -1.0, 1.0)));
    }

}  // namespace pe
