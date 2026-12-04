#include "ReportFigures.hpp"

namespace pe::report {
namespace {

    // ---------------------------------------------------------------- settings
    // Image pair used for the report (in dataDir)
    const std::string kLeftFile = "left_015.png";
    const std::string kRightFile = "right_015.png";

    // Crop used for all cropped figures (left image): x 420..1099, y 230..679
    const cv::Rect kCrop(420, 230, 680, 450);

    // Hand-drawn bounding boxes around the cube, for the "on cube" counts
    const cv::Rect kCubeLeft(735, 362, 238, 255);    // x 735..972, y 362..616
    const cv::Rect kCubeRight(488, 362, 218, 255);   // x 488..705, y 362..616

    // Wall region for the score statistics (left image): x 300..999, y 100..339
    const cv::Rect kWall(300, 100, 700, 240);

    // Name of a visible cube face from its normal (left camera frame: X right, Y down, Z forward)
    const char* faceName(const cv::Point3d& n) {
        if (n.y < -0.5) return "top";
        return n.x < 0.0 ? "left side" : "right side";
    }

    const double kLogMin = -5.0;      // lower end of the log colour scale
    const double kSharedDist = 2.0;   // px, "shared" corners
    const double kNearDist = 12.0;    // px, nearest-neighbour statistic

    // ---------------------------------------------------------------- helpers
    cv::Mat loadGray(const std::string& path) {
        cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (!img.empty()) img.convertTo(img, CV_64F);
        return img;
    }

    std::vector<double> values(const cv::Mat& m) {
        cv::Mat c = m.isContinuous() ? m : m.clone();
        return std::vector<double>(c.begin<double>(), c.end<double>());
    }

    // Percentile with linear interpolation between the two neighbouring ranks
    double percentile(std::vector<double> v, double p) {
        const double pos = p / 100.0 * (v.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = std::min(lo + 1, v.size() - 1);
        std::nth_element(v.begin(), v.begin() + lo, v.end());
        const double a = v[lo];
        const double b = (hi == lo) ? a : *std::min_element(v.begin() + lo + 1, v.end());
        return a + (pos - lo) * (b - a);
    }

    double maxOf(const cv::Mat& m) {
        double mx = 0.0;
        cv::minMaxLoc(m, nullptr, &mx);
        return mx;
    }

    std::vector<Corner> detect(const cv::Mat& score, CornerParams p, double quality, int maxCorners, int border) {
        p.quality = quality;
        p.maxCorners = maxCorners;
        return pickCorners(score, p, border);
    }

    int countInside(const std::vector<Corner>& cs, const cv::Rect& box) {
        int n = 0;
        for (const Corner& c : cs)   // inclusive box, like the hand-drawn limits
            if (c.x >= box.x && c.x <= box.x + box.width - 1 && c.y >= box.y && c.y <= box.y + box.height - 1) ++n;
        return n;
    }

    // Number of corners in a that have a corner of b within maxDist
    int countShared(const std::vector<Corner>& a, const std::vector<Corner>& b, double maxDist) {
        int n = 0;
        for (const Corner& p : a)
            for (const Corner& q : b) {
                const double dx = p.x - q.x, dy = p.y - q.y;
                if (dx * dx + dy * dy <= maxDist * maxDist) { ++n; break; }
            }
        return n;
    }

    // log10(score / max score), clipped from below at 10^floorExp
    cv::Mat logRelative(const cv::Mat& score, double floorExp) {
        const double mx = maxOf(score), lo = std::pow(10.0, floorExp);
        cv::Mat out(score.size(), CV_64F);
        for (int y = 0; y < score.rows; ++y) {
            const double* s = score.ptr<double>(y);
            double* o = out.ptr<double>(y);
            for (int x = 0; x < score.cols; ++x) o[x] = std::log10(std::max(s[x] / mx, lo));
        }
        return out;
    }

    // ---------------------------------------------------------------- drawing
    cv::Mat toBgr(const cv::Mat& gray) {
        cv::Mat u8, bgr;
        gray.convertTo(u8, CV_8U);
        cv::cvtColor(u8, bgr, cv::COLOR_GRAY2BGR);
        return bgr;
    }

    cv::Mat drawCorners(const cv::Mat& gray, const std::vector<Corner>& cs, const cv::Scalar& colour) {
        cv::Mat img = toBgr(gray);
        for (const Corner& c : cs) {
            cv::circle(img, {c.x, c.y}, 5, {0, 0, 0}, cv::FILLED, cv::LINE_AA);   // dark outline
            cv::circle(img, {c.x, c.y}, 4, colour, cv::FILLED, cv::LINE_AA);
        }
        return img(kCrop).clone();
    }

    // Signed gradient: 0 -> gray 128, +-(99.5th percentile of |g|) -> 255 / 0
    cv::Mat signedImage(const cv::Mat& g) {
        const double v = percentile(values(cv::abs(g)), 99.5);
        cv::Mat out;
        g.convertTo(out, CV_8U, 127.0 / v, 128.0);   // saturates outside [0, 255]
        return out;
    }

    cv::Mat sideBySide(const cv::Mat& a, const cv::Mat& b, int gap) {
        cv::Mat white(a.rows, gap, a.type(), cv::Scalar::all(255)), out;
        cv::hconcat(std::vector<cv::Mat>{a, white, b}, out);
        return out;
    }

    // log score in [kLogMin, 0] -> magma colours
    cv::Mat colourLog(const cv::Mat& logScore) {
        cv::Mat u8, bgr;
        logScore.convertTo(u8, CV_8U, 255.0 / -kLogMin, 255.0);   // kLogMin -> 0, 0 -> 255
        cv::applyColorMap(u8, bgr, cv::COLORMAP_MAGMA);
        return bgr;
    }

    // Vertical colour bar with tick labels and the threshold q = 0.01 (log10 = -2) in cyan
    cv::Mat colourBar(int height) {
        const int barW = 22, labelW = 50, pad = 12;
        cv::Mat out(height, barW + labelW, CV_8UC3, cv::Scalar::all(255));
        cv::Mat ramp(height - 2 * pad, 1, CV_8U);
        for (int i = 0; i < ramp.rows; ++i) ramp.at<uchar>(i) = cv::saturate_cast<uchar>(255.0 * (ramp.rows - 1 - i) / (ramp.rows - 1));
        cv::Mat bar;
        cv::applyColorMap(ramp, bar, cv::COLORMAP_MAGMA);
        cv::resize(bar, bar, {barW, ramp.rows}, 0, 0, cv::INTER_NEAREST);
        bar.copyTo(out(cv::Rect(0, pad, barW, ramp.rows)));
        cv::rectangle(out, cv::Rect(0, pad, barW, ramp.rows), {0, 0, 0}, 1);
        auto yOf = [&](double v) { return pad + static_cast<int>(std::lround((0.0 - v) / -kLogMin * (ramp.rows - 1))); };
        for (int v = 0; v >= static_cast<int>(kLogMin); --v) {
            const int y = yOf(v);
            cv::line(out, {barW, y}, {barW + 5, y}, {0, 0, 0}, 1);
            cv::putText(out, std::to_string(v), {barW + 8, y + 6}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1, cv::LINE_AA);
        }
        const int yT = yOf(-2.0);
        cv::line(out, {0, yT}, {barW, yT}, {255, 255, 0}, 3);   // cyan (BGR)
        return out;
    }

    std::string fmt(double v, int prec = 2) {
        std::ostringstream s;
        s << std::setprecision(prec) << v;
        return s.str();
    }

    // ---------------------------------------------------------------- per image
    struct ImageResult {
        int shi = 0, shiOnCube = 0;
        int harris = 0, harrisOnCube = 0;
        double harrisQ = 0;                   // quality giving the same count
        int harrisN = 0, harrisNOnCube = 0, shared = 0;
    };

    ImageResult analyse(const cv::Mat& gray, const cv::Rect& cube, const CornerParams& p, int border,
                        cv::Mat* shiScore = nullptr, cv::Mat* harrisScore = nullptr,
                        std::vector<Corner>* shiOut = nullptr, std::vector<Corner>* harrisOut = nullptr) {
        const StructureTensor m = structureTensor(sobelGradients(gray), p.window);
        const cv::Mat S = minEigenvalue(m);
        const cv::Mat R = harrisResponse(m, p.harrisK);

        ImageResult r;
        const auto shi = detect(S, p, p.quality, p.maxCorners, border);
        const auto har = detect(R, p, p.quality, p.maxCorners, border);
        r.shi = static_cast<int>(shi.size());       r.shiOnCube = countInside(shi, cube);
        r.harris = static_cast<int>(har.size());    r.harrisOnCube = countInside(har, cube);

        // lower the Harris quality until it finds at least as many corners, keep the strongest r.shi
        double q = p.quality;
        while (static_cast<int>(detect(R, p, q, p.maxCorners, border).size()) < r.shi) q /= 1.5;
        const auto harN = detect(R, p, q, r.shi, border);
        r.harrisQ = q;
        r.harrisN = static_cast<int>(harN.size());  r.harrisNOnCube = countInside(harN, cube);
        r.shared = countShared(shi, harN, kSharedDist);

        if (shiScore) *shiScore = S;
        if (harrisScore) *harrisScore = R;
        if (shiOut) *shiOut = shi;
        if (harrisOut) *harrisOut = har;
        return r;
    }

}  // namespace

int writeFeatureDetectionReport(const std::string& dataDir, const std::string& outDir) {
    const cv::Mat left = loadGray(dataDir + "/" + kLeftFile);
    const cv::Mat right = loadGray(dataDir + "/" + kRightFile);
    if (left.empty() || right.empty()) {
        std::cerr << "writeFeatureDetectionReport: cannot read images in " << dataDir << "\n";
        return 1;
    }
    std::filesystem::create_directories(outDir);

    const Config cfg{};                                // same parameters as the pipeline
    const CornerParams& p = cfg.corners;
    const int border = cfg.stereo.half + 1;          // same border as Step 1 in main()

    // ---- corners and counts (Table "Corners found by the two scores")
    cv::Mat S, R;
    std::vector<Corner> shiL, harL;
    const ImageResult rl = analyse(left, kCubeLeft, p, border, &S, &R, &shiL, &harL);
    const ImageResult rr = analyse(right, kCubeRight, p, border);

    // ---- figure: the stereo pair, left | right
    cv::imwrite(outDir + "/stereo_pair_rubiks_test.png", sideBySide(toBgr(left), toBgr(right), 20));

    // ---- figures: corner overlays
    cv::imwrite(outDir + "/rubik_corners_shitomasi.png", drawCorners(left, shiL, {0, 255, 0}));
    cv::imwrite(outDir + "/rubik_corners_harris.png", drawCorners(left, harL, {0, 140, 255}));

    // ---- figure: log-scale scores (Harris R <= 0 ends up at the lowest colour)
    const cv::Mat logS = logRelative(S, kLogMin), logR = logRelative(R, kLogMin);
    const cv::Mat panels = sideBySide(colourLog(logS(kCrop)), colourLog(logR(kCrop)), 12);
    const cv::Mat bar = colourBar(panels.rows);
    cv::Mat logFig;
    cv::hconcat(std::vector<cv::Mat>{panels, cv::Mat(panels.rows, 16, CV_8UC3, cv::Scalar::all(255)), bar}, logFig);
    cv::imwrite(outDir + "/rubik_score_log.png", logFig);

    // ---- figure: gradients
    const Gradients g = sobelGradients(left);
    cv::imwrite(outDir + "/rubik_gradients.png",
                sideBySide(signedImage(g.Ix)(kCrop), signedImage(g.Iy)(kCrop), 12));

    // ---- wall statistics (log10 relative score; floor far below anything that occurs)
    const std::vector<double> wallS = values(logRelative(S, -12.0)(kWall).clone());
    const std::vector<double> wallR = values(logRelative(R, -12.0)(kWall).clone());

    // ---- nearest-neighbour distances of the Shi-Tomasi corners on the cube (left)
    std::vector<Corner> onCube;
    for (const Corner& c : shiL)
        if (countInside({c}, kCubeLeft)) onCube.push_back(c);
    std::vector<double> nn;
    for (size_t i = 0; i < onCube.size(); ++i) {
        double best = 1e18;
        for (size_t j = 0; j < onCube.size(); ++j)
            if (i != j) best = std::min(best, std::hypot(onCube[i].x - onCube[j].x, onCube[i].y - onCube[j].y));
        nn.push_back(best);
    }
    const auto nearCount = std::count_if(nn.begin(), nn.end(), [](double d) { return d < kNearDist; });

    // ---- report values
    std::ostringstream o;
    o << "Feature detection report values (" << kLeftFile << " / " << kRightFile << ")\n"
      << "Parameters: window " << p.window << "x" << p.window << ", q = " << p.quality
      << ", minDist = " << p.minDist << " px, border = " << border << " px, maxCorners = " << p.maxCorners
      << ", Harris k = " << p.harrisK << "\n\n";
    auto row = [&](const char* name, const ImageResult& r) {
        o << name << ":\n"
          << "  Shi-Tomasi, q = " << p.quality << ": " << r.shi << " corners, " << r.shiOnCube << " on cube\n"
          << "  Harris,     q = " << p.quality << ": " << r.harris << " corners, " << r.harrisOnCube << " on cube\n"
          << "  Harris, same count (q = " << fmt(r.harrisQ) << "): " << r.harrisN << " corners, "
          << r.harrisNOnCube << " on cube, shared with Shi-Tomasi (<= " << kSharedDist << " px): " << r.shared << "\n";
    };
    row("Left image", rl);
    row("Right image", rr);
    o << "\nWall, log10(score / max score), left image:\n"
      << "  Shi-Tomasi: median " << fmt(percentile(wallS, 50), 3) << ", 99th percentile " << fmt(percentile(wallS, 99), 3) << "\n"
      << "  Harris:     median " << fmt(percentile(wallR, 50), 3) << ", 99th percentile " << fmt(percentile(wallR, 99), 3) << "\n"
      << "  threshold q = " << p.quality << " -> " << fmt(std::log10(p.quality), 3) << "\n"
      << "\nShi-Tomasi corners on the cube (left): " << onCube.size() << ", nearest other corner < "
      << kNearDist << " px: " << nearCount << " (median distance " << fmt(percentile(nn, 50), 3) << " px)\n";

    std::cout << o.str();
    std::ofstream(outDir + "/report_values.txt") << o.str();
    std::cout << "Report figures written to " << outDir << "/\n";
    return 0;
}


// ======================================================================= Step 2
namespace {

    // Example corners (left image) for the ZNCC curve figure: accepted / ambiguous / low score
    struct Example { int x, y; const char* label; };
    const Example kExamples[] = {
        {913, 525, "accepted"},
        {864, 532, "rejected: ambiguous"},
        {827, 464, "rejected: low ZNCC"},
    };

    // Rows shown in the match figure (both images): the rows of kCrop, full width
    const int kMatchY0 = kCrop.y, kMatchRows = kCrop.height;

    // Colour scale of the match lines (disparity in px)
    const double kDispLo = 150.0, kDispHi = 400.0;

    cv::Vec3b jet(double t) {   // t in [0, 1] -> BGR from OpenCV's JET colour map
        cv::Mat px(1, 1, CV_8U, cv::Scalar(cv::saturate_cast<uchar>(255.0 * std::clamp(t, 0.0, 1.0)))), c;
        cv::applyColorMap(px, c, cv::COLORMAP_JET);
        return c.at<cv::Vec3b>(0, 0);
    }

    // Left | right (rows of kCrop), one line per match coloured by disparity
    cv::Mat drawMatchFigure(const cv::Mat& left, const cv::Mat& right, const std::vector<StereoMatch>& ms) {
        cv::Mat both;
        cv::hconcat(left, right, both);
        cv::Mat img = toBgr(both);
        for (const StereoMatch& m : ms) {
            const cv::Vec3b c = jet((m.disparity - kDispLo) / (kDispHi - kDispLo));
            const cv::Point pl(m.xL, m.y), pr(static_cast<int>(std::lround(m.xR)) + left.cols, m.y);
            cv::line(img, pl, pr, cv::Scalar(c[0], c[1], c[2]), 1, cv::LINE_AA);
        }
        for (const StereoMatch& m : ms)   // points on top of the lines
            for (const cv::Point& p : {cv::Point(m.xL, m.y), cv::Point(static_cast<int>(std::lround(m.xR)) + left.cols, m.y)}) {
                cv::circle(img, p, 5, {0, 0, 0}, cv::FILLED, cv::LINE_AA);
                cv::circle(img, p, 4, {0, 255, 0}, cv::FILLED, cv::LINE_AA);
            }
        return img(cv::Rect(0, kMatchY0, img.cols, kMatchRows)).clone();
    }

    // Same drawing as drawMatches() in project_pose_estimation.cpp (full images, JET over dMin..dMax)
    cv::Mat drawMatchesMain(const cv::Mat& left, const cv::Mat& right, const std::vector<StereoMatch>& ms,
                            const StereoParams& p) {
        cv::Mat both;
        cv::hconcat(left, right, both);
        cv::Mat bgr = toBgr(both);
        for (const StereoMatch& m : ms) {
            const cv::Vec3b c = jet((m.disparity - p.dMin) / double(p.dMax - p.dMin));
            const cv::Point pl(m.xL, m.y), pr(static_cast<int>(std::lround(m.xR)) + left.cols, m.y);
            cv::line(bgr, pl, pr, cv::Scalar(c[0], c[1], c[2]), 1, cv::LINE_AA);
            cv::circle(bgr, pl, 3, {0, 255, 0}, -1, cv::LINE_AA);
            cv::circle(bgr, pr, 3, {0, 255, 0}, -1, cv::LINE_AA);
        }
        return bgr;
    }

    // Horizontal colour bar for the disparity scale, with labels
    cv::Mat disparityBar(int width) {
        const int h = 18, pad = 160, H = 44;
        cv::Mat out(H, width, CV_8UC3, cv::Scalar::all(255));
        for (int x = pad; x < width - pad; ++x) {
            const cv::Vec3b c = jet(double(x - pad) / (width - 2 * pad - 1));
            cv::line(out, {x, 4}, {x, 4 + h}, cv::Scalar(c[0], c[1], c[2]), 1);
        }
        cv::rectangle(out, cv::Rect(pad, 4, width - 2 * pad, h + 1), {0, 0, 0}, 1);
        for (double d = kDispLo; d <= kDispHi + 1e-9; d += 50.0) {
            const int x = pad + static_cast<int>(std::lround((d - kDispLo) / (kDispHi - kDispLo) * (width - 2 * pad - 1)));
            cv::line(out, {x, 4 + h}, {x, 4 + h + 5}, {0, 0, 0}, 1);
            const std::string t = std::to_string(static_cast<int>(d));
            cv::putText(out, t, {x - 12, H - 2}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1, cv::LINE_AA);
        }
        cv::putText(out, "disparity [px]", {pad - 140, 4 + h}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1, cv::LINE_AA);
        return out;
    }

    // One ZNCC-vs-disparity plot
    cv::Mat curvePlot(const RowSearch& r, const StereoParams& p, const std::string& title) {
        const int W = 520, H = 330, l = 52, rgt = 14, top = 34, bot = 46;
        cv::Mat img(H, W, CV_8UC3, cv::Scalar::all(255));
        auto X = [&](double d) { return l + static_cast<int>(std::lround((d - p.dMin) / double(p.dMax - p.dMin) * (W - l - rgt))); };
        auto Y = [&](double z) { return top + static_cast<int>(std::lround((1.0 - z) / 2.0 * (H - top - bot))); };   // z in [-1, 1]

        // grid, axes, ticks
        for (double z = -1.0; z <= 1.0 + 1e-9; z += 0.5) {
            cv::line(img, {l, Y(z)}, {W - rgt, Y(z)}, {225, 225, 225}, 1);
            std::ostringstream t; t << std::fixed << std::setprecision(1) << z;
            cv::putText(img, t.str(), {6, Y(z) + 5}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 0, 0}, 1, cv::LINE_AA);
        }
        for (int d = 100; d <= p.dMax; d += 100) {
            cv::line(img, {X(d), top}, {X(d), H - bot}, {225, 225, 225}, 1);
            cv::putText(img, std::to_string(d), {X(d) - 14, H - bot + 18}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 0, 0}, 1, cv::LINE_AA);
        }
        cv::rectangle(img, cv::Point(l, top), cv::Point(W - rgt, H - bot), {0, 0, 0}, 1);
        cv::putText(img, "disparity [px]", {W / 2 - 50, H - 8}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1, cv::LINE_AA);
        cv::putText(img, title, {l, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 0, 0}, 1, cv::LINE_AA);

        // acceptance threshold minZncc (dashed red)
        for (int x = l; x < W - rgt; x += 10)
            cv::line(img, {x, Y(p.minZncc)}, {std::min(x + 5, W - rgt), Y(p.minZncc)}, {40, 40, 200}, 1, cv::LINE_AA);

        // the curve
        std::vector<cv::Point> pts;
        for (size_t k = 0; k < r.d.size(); ++k) pts.push_back({X(r.d[k]), Y(r.curve[k])});
        cv::polylines(img, pts, false, {160, 80, 20}, 1, cv::LINE_AA);

        // best peak and best competing peak (> peakExclusion px away)
        size_t ib = 0;
        for (size_t k = 1; k < r.curve.size(); ++k) if (r.curve[k] > r.curve[ib]) ib = k;
        size_t is = r.curve.size();
        for (size_t k = 0; k < r.curve.size(); ++k)
            if (std::abs(r.d[k] - r.d[ib]) > p.peakExclusion && (is == r.curve.size() || r.curve[k] > r.curve[is])) is = k;
        cv::circle(img, pts[ib], 5, {0, 160, 0}, cv::FILLED, cv::LINE_AA);
        if (is < pts.size()) cv::circle(img, pts[is], 5, {0, 140, 255}, cv::FILLED, cv::LINE_AA);
        return img;
    }

    void range(const std::vector<StereoMatch>& ms, bool (*keep)(const StereoMatch&), double& lo, double& hi, int& n) {
        lo = 1e18; hi = -1e18; n = 0;
        for (const StereoMatch& m : ms)
            if (keep(m)) { lo = std::min(lo, m.disparity); hi = std::max(hi, m.disparity); ++n; }
    }

    bool onCubeLeft(int x, int y) {
        return x >= kCubeLeft.x && x <= kCubeLeft.x + kCubeLeft.width - 1 && y >= kCubeLeft.y && y <= kCubeLeft.y + kCubeLeft.height - 1;
    }

}  // namespace

int writeStereoCorrespondenceReport(const std::string& dataDir, const std::string& outDir) {
    const cv::Mat left = loadGray(dataDir + "/" + kLeftFile);
    const cv::Mat right = loadGray(dataDir + "/" + kRightFile);
    if (left.empty() || right.empty()) {
        std::cerr << "writeStereoCorrespondenceReport: cannot read images in " << dataDir << "\n";
        return 1;
    }
    std::filesystem::create_directories(outDir);

    Config cfg{};   // non-const: dbScan takes CameraParams&
    const StereoParams& sp = cfg.stereo;
    const int border = sp.half + 1;

    // ---- Step 1 + Step 2, exactly as in main()
    const std::vector<Corner> corners = detectCorners(left, cfg.corners, border);
    MatchStats st;
    const std::vector<StereoMatch> ms = matchCorners(left, right, corners, sp, &st);

    // ---- figure: matches
    const cv::Mat matchImg = drawMatchFigure(left, right, ms);
    cv::Mat matchFig;
    cv::vconcat(matchImg, disparityBar(matchImg.cols), matchFig);
    cv::imwrite(outDir + "/rubik_matches.png", matchFig);
    cv::imwrite(outDir + "/step2_matches.png", drawMatchesMain(left, right, ms, sp));

    // ---- figure: ZNCC curves of the example corners
    std::vector<cv::Mat> plots;
    std::ostringstream ex;
    for (const Example& e : kExamples) {
        const RowSearch r = searchRow(left, right, e.x, e.y, +1, sp, true);
        std::ostringstream title;
        title << "Corner at (" << e.x << ", " << e.y << ") " << e.label;
        plots.push_back(curvePlot(r, sp, title.str()));
        ex << "  (" << e.x << ", " << e.y << ") " << e.label << ": best " << fmt(r.best, 3)
           << " at d = " << fmt(r.disparity, 4) << " px, second " << fmt(r.second, 3)
           << ", margin " << fmt(r.best - r.second, 2) << "\n";
    }
    cv::Mat curves;
    cv::hconcat(plots, curves);
    cv::imwrite(outDir + "/rubik_zncc_curves.png", curves);

    // ---- where the matches and the rejections are
    int matchedOnCube = 0;
    for (const StereoMatch& m : ms) if (onCubeLeft(m.xL, m.y)) ++matchedOnCube;
    double cubeLo, cubeHi, wallLo, wallHi; int nCube, nWall;
    range(ms, [](const StereoMatch& m) { return onCubeLeft(m.xL, m.y); }, cubeLo, cubeHi, nCube);
    range(ms, [](const StereoMatch& m) { return !onCubeLeft(m.xL, m.y); }, wallLo, wallHi, nWall);
    std::vector<double> best;
    for (const StereoMatch& m : ms) best.push_back(m.zncc);

    std::ostringstream o;
    o << "Stereo correspondence report values (" << kLeftFile << " / " << kRightFile << ")\n"
      << "Parameters: patch " << 2 * sp.half + 1 << "x" << 2 * sp.half + 1 << ", disparity " << sp.dMin << ".." << sp.dMax
      << " px, minZncc = " << sp.minZncc << ", minUnique = " << sp.minUnique << ", peakExclusion = " << sp.peakExclusion
      << " px, lrTol = " << sp.lrTol << " px\n\n"
      << "Corners: " << st.corners << "\n"
      << "  rejected, no valid peak:          " << st.noPeak << "\n"
      << "  rejected, ZNCC < minZncc:         " << st.lowScore << "\n"
      << "  rejected, ambiguous:              " << st.ambiguous << "\n"
      << "  rejected, failed left-right check:" << st.failedLR << "\n"
      << "  accepted:                         " << st.matched << " (" << matchedOnCube << " on cube, "
      << st.matched - matchedOnCube << " on the wall)\n\n"
      << "Disparity of accepted matches:\n"
      << "  cube: " << fmt(cubeLo, 4) << " .. " << fmt(cubeHi, 4) << " px (" << nCube << ")\n"
      << "  wall: " << fmt(wallLo, 4) << " .. " << fmt(wallHi, 4) << " px (" << nWall << ")\n"
      << "Best ZNCC of accepted matches: median " << fmt(percentile(best, 50), 3)
      << ", min " << fmt(*std::min_element(best.begin(), best.end()), 3) << "\n\n"
      << "Example corners (ZNCC curve figure):\n" << ex.str();

    // Rejections on the cube, by reason and by face. A rejected corner has no 3D point, so it gets
    // the face of the nearest accepted corner that the plane fitting assigned to a face (<= 30 px).
    std::vector<cv::Point> facePx;
    std::vector<std::string> faceOf;
    {
        const std::vector<cv::Point3d> cube = dbScan(ms, cfg.camera, cfg.dbscan);
        const std::vector<Plane> faces = fitFaces(cube, cfg.planes);
        for (const Plane& f : faces)
            for (int i : f.indices) { facePx.push_back(project(cube[i], cfg.camera)); faceOf.push_back(faceName(f.normal)); }
    }
    auto faceAt = [&](int x, int y) -> std::string {
        double best = 30.0 * 30.0; std::string name = "unknown";
        for (size_t i = 0; i < facePx.size(); ++i) {
            const double dx = facePx[i].x - x, dy = facePx[i].y - y;
            if (dx * dx + dy * dy <= best) { best = dx * dx + dy * dy; name = faceOf[i]; }
        }
        return name;
    };
    std::map<std::string, int> lowBy, ambBy, lrBy, accBy;
    int low = 0, amb = 0;
    for (const Corner& c : corners) {
        if (!onCubeLeft(c.x, c.y)) continue;
        const RowSearch f = searchRow(left, right, c.x, c.y, +1, sp);
        if (!f.valid) continue;
        bool accepted = false;
        for (const StereoMatch& m : ms) if (m.xL == c.x && m.y == c.y) accepted = true;
        if (f.best < sp.minZncc) { ++low; ++lowBy[faceAt(c.x, c.y)]; }
        else if (f.best - f.second < sp.minUnique) { ++amb; ++ambBy[faceAt(c.x, c.y)]; }
        else if (accepted) ++accBy[faceAt(c.x, c.y)];
        else ++lrBy[faceAt(c.x, c.y)];
    }
    auto list = [](const std::map<std::string, int>& m) {
        std::ostringstream t;
        for (const auto& [k, v] : m) t << " " << k << " " << v << ";";
        return t.str();
    };
    o << "\nRejected corners on the cube, by face (face of the nearest assigned point within 30 px):\n"
      << "  low ZNCC:  " << low << " ->" << list(lowBy) << "\n"
      << "  ambiguous: " << amb << " ->" << list(ambBy) << "\n"
      << "  left-right check failed ->" << list(lrBy) << "\n"
      << "  accepted (on cube box) ->" << list(accBy) << "\n"
      << "Faces of the example corners:";
    for (const Example& e : kExamples) o << " (" << e.x << ", " << e.y << ") " << faceAt(e.x, e.y) << ";";
    o << "\n";
    {   // accepted matches that DBSCAN removes later, and the disparity range of the kept cube points
        const std::vector<cv::Point3d> cube = dbScan(ms, cfg.camera, cfg.dbscan);
        double lo = 1e18, hi = -1e18;
        o << "Accepted matches removed later by DBSCAN:\n";
        for (const StereoMatch& m : ms) {
            const cv::Point3d P = triangulate(m, cfg.camera);
            bool kept = false;
            for (const cv::Point3d& Q : cube) if (cv::norm(P - Q) < 1e-9) kept = true;
            if (kept) { lo = std::min(lo, m.disparity); hi = std::max(hi, m.disparity); }
            else o << "  (" << m.xL << ", " << m.y << ") d = " << fmt(m.disparity, 4) << " px"
                   << (onCubeLeft(m.xL, m.y) ? "  [inside the cube box: mismatch]" : "  [off the cube]") << "\n";
        }
        o << "Disparity of the matches kept as cube points: " << fmt(lo, 4) << " .. " << fmt(hi, 4) << " px\n";
    }

    // Ambiguous rejections whose competing value lies on the flank of the best peak itself
    int flank = 0;
    for (const Corner& c : corners) {
        const RowSearch f = searchRow(left, right, c.x, c.y, +1, sp, true);
        if (!f.valid || f.best < sp.minZncc || f.best - f.second >= sp.minUnique) continue;
        size_t ib = 0, is = 0;
        for (size_t k = 1; k < f.curve.size(); ++k) if (f.curve[k] > f.curve[ib]) ib = k;
        double sv = -2.0;
        for (size_t k = 0; k < f.curve.size(); ++k)
            if (std::abs(f.d[k] - f.d[ib]) > sp.peakExclusion && f.curve[k] > sv) { sv = f.curve[k]; is = k; }
        if (std::abs(f.d[is] - f.d[ib]) <= sp.half) ++flank;
    }
    o << "\nAmbiguous rejections with the competing value within " << sp.half
      << " px of the best peak (flank of the same peak): " << flank << " of " << st.ambiguous << "\n"
      << "Sensitivity to peakExclusion:\n";
    for (int ex : {sp.peakExclusion, sp.half}) {
        StereoParams q = sp;
        q.peakExclusion = ex;
        MatchStats s2;
        matchCorners(left, right, corners, q, &s2);
        o << "  peakExclusion = " << ex << " px: " << s2.matched << " accepted, " << s2.ambiguous
          << " ambiguous, " << s2.failedLR << " failed left-right check\n";
    }

    std::cout << o.str();
    std::ofstream(outDir + "/stereo_values.txt") << o.str();
    std::cout << "Stereo report figures written to " << outDir << "/\n";
    return 0;
}


// ======================================================================= Step 3
namespace {


    // Depth colour scale for the 3D figure (mm): near = red, far = blue (JET reversed)
    cv::Scalar depthColour(double z, double zNear, double zFar) {
        const cv::Vec3b c = jet(1.0 - (z - zNear) / (zFar - zNear));
        return cv::Scalar(c[0], c[1], c[2]);
    }

    // Top view (X right, Z down = away from the camera) of the cube points, equal axis scale
    cv::Mat topView(const std::vector<cv::Point3d>& pts, double zNear, double zFar, int H) {
        const int l = 60, r = 20, t = 34, b = 46;
        double x0 = 1e18, x1 = -1e18, z0 = 1e18, z1 = -1e18;
        for (const cv::Point3d& P : pts) { x0 = std::min(x0, P.x); x1 = std::max(x1, P.x); z0 = std::min(z0, P.z); z1 = std::max(z1, P.z); }
        x0 = std::floor(x0 / 10) * 10 - 10; x1 = std::ceil(x1 / 10) * 10 + 10;
        z0 = std::floor(z0 / 10) * 10 - 10; z1 = std::ceil(z1 / 10) * 10 + 10;
        const double scale = (H - t - b) / (z1 - z0);                // px per mm, same for X and Z
        const int W = l + r + static_cast<int>(std::lround((x1 - x0) * scale));
        cv::Mat img(H, W, CV_8UC3, cv::Scalar::all(255));
        auto X = [&](double x) { return l + static_cast<int>(std::lround((x - x0) * scale)); };
        auto Z = [&](double z) { return t + static_cast<int>(std::lround((z - z0) * scale)); };

        for (double x = x0; x <= x1 + 1e-9; x += 20) {
            cv::line(img, {X(x), t}, {X(x), H - b}, {225, 225, 225}, 1);
            cv::putText(img, std::to_string(static_cast<int>(x)), {X(x) - 12, H - b + 18}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 0, 0}, 1, cv::LINE_AA);
        }
        for (double z = z0; z <= z1 + 1e-9; z += 20) {
            cv::line(img, {l, Z(z)}, {W - r, Z(z)}, {225, 225, 225}, 1);
            cv::putText(img, std::to_string(static_cast<int>(z)), {8, Z(z) + 5}, cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 0, 0}, 1, cv::LINE_AA);
        }
        cv::rectangle(img, cv::Point(l, t), cv::Point(W - r, H - b), {0, 0, 0}, 1);
        cv::putText(img, "X [mm]", {W / 2 - 20, H - 8}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1, cv::LINE_AA);
        cv::putText(img, "Z [mm]   top view of the cube points", {8, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1, cv::LINE_AA);
        for (const cv::Point3d& P : pts) {
            cv::circle(img, {X(P.x), Z(P.z)}, 5, {0, 0, 0}, cv::FILLED, cv::LINE_AA);
            cv::circle(img, {X(P.x), Z(P.z)}, 4, depthColour(P.z, zNear, zFar), cv::FILLED, cv::LINE_AA);
        }
        return img;
    }

}  // namespace

int writeTriangulationReport(const std::string& dataDir, const std::string& outDir) {
    const cv::Mat left = loadGray(dataDir + "/" + kLeftFile);
    const cv::Mat right = loadGray(dataDir + "/" + kRightFile);
    if (left.empty() || right.empty()) {
        std::cerr << "writeTriangulationReport: cannot read images in " << dataDir << "\n";
        return 1;
    }
    std::filesystem::create_directories(outDir);

    Config cfg{};
    const CameraParams& cam = cfg.camera;
    const std::vector<Corner> corners = detectCorners(left, cfg.corners, cfg.stereo.half + 1);
    const std::vector<StereoMatch> ms = matchCorners(left, right, corners, cfg.stereo);

    // ---- Step 3: triangulation of every match, then DBSCAN as in main()
    std::vector<cv::Point3d> pts;
    for (const StereoMatch& m : ms) pts.push_back(triangulate(m, cam));
    const std::vector<cv::Point3d> cube = dbScan(ms, cfg.camera, cfg.dbscan);
    auto inCube = [&](const cv::Point3d& P) {
        for (const cv::Point3d& Q : cube) if (cv::norm(P - Q) < 1e-9) return true;
        return false;
    };

    double zc0 = 1e18, zc1 = -1e18, zw0 = 1e18, zw1 = -1e18;
    int nRemoved = 0;
    for (const cv::Point3d& P : pts) {
        if (inCube(P)) { zc0 = std::min(zc0, P.z); zc1 = std::max(zc1, P.z); }
        else { zw0 = std::min(zw0, P.z); zw1 = std::max(zw1, P.z); ++nRemoved; }
    }
    double extent = 0.0;
    for (size_t i = 0; i < cube.size(); ++i)
        for (size_t j = i + 1; j < cube.size(); ++j) extent = std::max(extent, cv::norm(cube[i] - cube[j]));

    // ---- figure: left image with the points (colour = depth, white = removed) | top view
    cv::Mat img = toBgr(left);
    for (size_t i = 0; i < ms.size(); ++i) {
        const cv::Point p(ms[i].xL, ms[i].y);
        if (inCube(pts[i])) {
            cv::circle(img, p, 6, {0, 0, 0}, cv::FILLED, cv::LINE_AA);
            cv::circle(img, p, 5, depthColour(pts[i].z, zc0, zc1), cv::FILLED, cv::LINE_AA);
        } else {   // removed by DBSCAN: white ring
            cv::circle(img, p, 6, {0, 0, 0}, 3, cv::LINE_AA);
            cv::circle(img, p, 6, {255, 255, 255}, 1, cv::LINE_AA);
        }
    }
    const cv::Mat overlay = img(kCrop).clone();
    const cv::Mat top = topView(cube, zc0, zc1, overlay.rows);
    cv::Mat fig;
    cv::hconcat(std::vector<cv::Mat>{overlay, cv::Mat(overlay.rows, 12, CV_8UC3, cv::Scalar::all(255)), top}, fig);
    cv::imwrite(outDir + "/rubik_points3d.png", fig);

    // ---- depth resolution: dZ/dd = Z^2 / (f B) per pixel of disparity
    auto dzPerPx = [&](double z) { return z * z / (cam.fx * cam.baseline); };
    const double cubeEdge = 57.0;

    std::ostringstream o;
    o << "Triangulation report values (" << kLeftFile << " / " << kRightFile << ")\n"
      << "Camera (Config.hpp): fx = " << cam.fx << " px, fy = " << cam.fy << " px, cx = " << cam.cx
      << " px, cy = " << cam.cy << " px, baseline = " << cam.baseline << " mm\n"
      << "DBSCAN: eps = " << cfg.dbscan.minDist << " mm, minPts = " << cfg.dbscan.minPts << "\n\n"
      << "Triangulated points: " << pts.size() << "\n"
      << "  kept by DBSCAN (cube): " << cube.size() << ", Z = " << fmt(zc0, 4) << " .. " << fmt(zc1, 4) << " mm\n"
      << "  removed by DBSCAN:     " << nRemoved << ", Z = " << fmt(zw0, 4) << " .. " << fmt(zw1, 4) << " mm\n"
      << "Largest distance between two cube points: " << fmt(extent, 3) << " mm"
      << " (cube " << cubeEdge << " mm: face diagonal " << fmt(cubeEdge * std::sqrt(2.0), 3)
      << " mm, space diagonal " << fmt(cubeEdge * std::sqrt(3.0), 3) << " mm)\n"
      << "Depth change per 1 px of disparity, Z^2 / (f B):\n"
      << "  nearest cube point (Z = " << fmt(zc0, 4) << " mm): " << fmt(dzPerPx(zc0), 2) << " mm\n"
      << "  farthest cube point (Z = " << fmt(zc1, 4) << " mm): " << fmt(dzPerPx(zc1), 2) << " mm\n"
      << "  farthest removed point (Z = " << fmt(zw1, 4) << " mm): " << fmt(dzPerPx(zw1), 2) << " mm\n";
    o << "Removed points:\n";
    for (size_t i = 0; i < ms.size(); ++i)
        if (!inCube(pts[i]))
            o << "  (" << ms[i].xL << ", " << ms[i].y << ") Z = " << fmt(pts[i].z, 4) << " mm"
              << (onCubeLeft(ms[i].xL, ms[i].y) ? "  [inside the cube box]" : "  [off the cube]") << "\n";

    std::cout << o.str();
    std::ofstream(outDir + "/triangulation_values.txt") << o.str();
    std::cout << "Triangulation report figures written to " << outDir << "/\n";
    return 0;
}


// ======================================================================= Step 4
namespace {

    const cv::Scalar kFaceColours[] = {{230, 120, 30}, {40, 170, 40}, {40, 40, 220}};   // BGR: blue, green, red
    const char* kFaceNames[] = {"blue", "green", "red"};

    double angleDeg(const cv::Point3d& a, const cv::Point3d& b) {
        return std::acos(std::clamp(a.dot(b), -1.0, 1.0)) * 180.0 / CV_PI;
    }

    // Arrow along the normal, drawn from the projected centroid
    void drawNormal(cv::Mat& img, const Plane& f, const CameraParams& cam, double lengthMm, const cv::Scalar& colour) {
        const cv::Point2d a = project(f.centroid, cam);
        const cv::Point2d b = project(f.centroid + lengthMm * f.normal, cam);
        cv::arrowedLine(img, a, b, {0, 0, 0}, 5, cv::LINE_AA, 0, 0.2);
        cv::arrowedLine(img, a, b, colour, 3, cv::LINE_AA, 0, 0.2);
    }

}  // namespace

int writePlaneFittingReport(const std::string& dataDir, const std::string& outDir) {
    const cv::Mat left = loadGray(dataDir + "/" + kLeftFile);
    const cv::Mat right = loadGray(dataDir + "/" + kRightFile);
    if (left.empty() || right.empty()) {
        std::cerr << "writePlaneFittingReport: cannot read images in " << dataDir << "\n";
        return 1;
    }
    std::filesystem::create_directories(outDir);

    Config cfg{};
    const CameraParams& cam = cfg.camera;
    const PlaneParams& pp = cfg.planes;

    // ---- Steps 1-4 as in main()
    const std::vector<Corner> corners = detectCorners(left, cfg.corners, cfg.stereo.half + 1);
    const std::vector<StereoMatch> ms = matchCorners(left, right, corners, cfg.stereo);
    const std::vector<cv::Point3d> cube = dbScan(ms, cfg.camera, cfg.dbscan);
    const std::vector<Plane> faces = fitFaces(cube, pp);

    // ---- figure: cube points coloured by face + normals
    cv::Mat img = toBgr(left);
    std::vector<bool> assigned(cube.size(), false);
    for (size_t f = 0; f < faces.size() && f < 3; ++f)
        for (int i : faces[f].indices) {
            assigned[i] = true;
            const cv::Point p = project(cube[i], cam);
            cv::circle(img, p, 6, {0, 0, 0}, cv::FILLED, cv::LINE_AA);
            cv::circle(img, p, 5, kFaceColours[f], cv::FILLED, cv::LINE_AA);
        }
    for (size_t i = 0; i < cube.size(); ++i)
        if (!assigned[i]) {   // not on any face: white ring
            const cv::Point p = project(cube[i], cam);
            cv::circle(img, p, 6, {0, 0, 0}, 3, cv::LINE_AA);
            cv::circle(img, p, 6, {255, 255, 255}, 1, cv::LINE_AA);
        }
    for (size_t f = 0; f < faces.size() && f < 3; ++f) drawNormal(img, faces[f], cam, 30.0, kFaceColours[f]);
    cv::imwrite(outDir + "/rubik_planes.png", img(kCrop).clone());

    // ---- values
    std::ostringstream o;
    o << std::fixed;
    o << "Plane fitting report values (" << kLeftFile << " / " << kRightFile << ")\n"
      << "Camera (Config.hpp): fx = " << std::setprecision(2) << cam.fx << " px, cx = " << cam.cx << " px, cy = "
      << cam.cy << " px, baseline = " << cam.baseline << " mm\n"
      << "RANSAC: threshold = " << std::setprecision(1) << pp.threshold << " mm, iterations = " << pp.iterations
      << ", perpendicularity limit |n_i . n_j| <= " << std::setprecision(2) << pp.perpendicularityLimit
      << " (angle " << std::setprecision(1) << std::acos(pp.perpendicularityLimit) * 180.0 / CV_PI << " .. "
      << 180.0 - std::acos(pp.perpendicularityLimit) * 180.0 / CV_PI << " deg), min inliers = " << pp.minInIiers
      << ", max faces = " << pp.maxFaces << "\n\n"
      << "Cube points: " << cube.size() << ", faces found: " << faces.size() << "\n";
    int nAssigned = 0;
    for (size_t f = 0; f < faces.size(); ++f) {
        const Plane& pl = faces[f];
        double maxDist = 0.0;
        for (int i : pl.indices) maxDist = std::max(maxDist, std::abs(pointPlaneDistance(cube[i], pl)));
        nAssigned += static_cast<int>(pl.indices.size());
        o << "  face " << f + 1 << " (" << (f < 3 ? kFaceNames[f] : "-") << ", " << faceName(pl.normal) << "): " << pl.indices.size() << " points, RMS "
          << std::setprecision(2) << pl.rms << " mm, max distance " << maxDist << " mm\n"
          << "    normal (" << std::setprecision(3) << pl.normal.x << ", " << pl.normal.y << ", " << pl.normal.z
          << "), centroid (" << std::setprecision(1) << pl.centroid.x << ", " << pl.centroid.y << ", "
          << pl.centroid.z << ") mm\n";
    }
    o << "  points not on any face: " << static_cast<int>(cube.size()) - nAssigned << "\n"
      << "Angles between the normals:\n";
    for (size_t i = 0; i < faces.size(); ++i)
        for (size_t j = i + 1; j < faces.size(); ++j)
            o << "  face " << i + 1 << " - face " << j + 1 << ": " << std::setprecision(1)
              << angleDeg(faces[i].normal, faces[j].normal) << " deg\n";

    // ---- sensitivity: focal length and RANSAC settings
    auto anglesFor = [&](const CameraParams& c, const PlaneParams& p) {
        const std::vector<Plane> fs = fitFaces(dbScan(ms, const_cast<CameraParams&>(c), cfg.dbscan), p);
        std::ostringstream a;
        a << std::fixed << std::setprecision(1) << fs.size() << " faces, points";
        for (const Plane& f : fs) a << " " << f.indices.size();
        a << ", angles";
        for (size_t i = 0; i < fs.size(); ++i)
            for (size_t j = i + 1; j < fs.size(); ++j) a << " " << angleDeg(fs[i].normal, fs[j].normal);
        return a.str();
    };
    o << "\nSensitivity to the focal length (all else unchanged):\n";
    for (double f : {600.0, 640.0, cam.fx, 700.0}) {
        CameraParams c = cam;
        c.fx = c.fy = f;
        o << "  f = " << std::setprecision(2) << f << " px: " << anglesFor(c, pp) << "\n";
    }
    o << "Sensitivity to the RANSAC settings:\n";
    for (const auto& [tau, iters] : std::vector<std::pair<double, int>>{{pp.threshold, pp.iterations}, {1.5, 2000}}) {
        PlaneParams q = pp;
        q.threshold = tau;
        q.iterations = iters;
        o << "  threshold " << std::setprecision(1) << tau << " mm, " << iters << " iterations: " << anglesFor(cam, q) << "\n";
    }

    std::cout << o.str();
    std::ofstream(outDir + "/planes_values.txt") << o.str();
    std::cout << "Plane fitting report figures written to " << outDir << "/\n";
    return 0;
}


// ======================================================================= Step 6
namespace {

    // Colour of a face by its name, so both panels use the same colour for the same face
    cv::Scalar faceColour(const std::string& name) {
        if (name == "top") return {40, 170, 40};         // green
        if (name == "left side") return {40, 40, 220};   // red
        return {230, 120, 30};                           // blue: right side
    }

    // Tight crop around the cube points (+ margin), upscaled for readability
    struct Zoom {
        cv::Rect roi;
        double s;
        cv::Point2d map(const cv::Point2d& p) const { return {(p.x - roi.x) * s, (p.y - roi.y) * s}; }
        cv::Point pt(const cv::Point2d& p) const { const cv::Point2d q = map(p); return {cvRound(q.x), cvRound(q.y)}; }
    };

    Zoom zoomAround(const std::vector<cv::Point3d>& pts, const CameraParams& cam, const cv::Size& img, int margin, double s) {
        double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
        for (const cv::Point3d& P : pts) {
            const cv::Point2d p = project(P, cam);
            x0 = std::min(x0, p.x); y0 = std::min(y0, p.y); x1 = std::max(x1, p.x); y1 = std::max(y1, p.y);
        }
        cv::Rect r(cvRound(x0) - margin, cvRound(y0) - margin, cvRound(x1 - x0) + 2 * margin, cvRound(y1 - y0) + 2 * margin);
        r &= cv::Rect(0, 0, img.width, img.height);
        return {r, s};
    }

    // Crop of a fixed size (px, before scaling), centred on the projected points and moved
    // back inside the image if needed, so every figure made with it has the same size.
    Zoom zoomFixed(const std::vector<cv::Point3d>& pts, const CameraParams& cam, const cv::Size& img,
                   const cv::Size& size, double s) {
        double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
        for (const cv::Point3d& P : pts) {
            const cv::Point2d p = project(P, cam);
            x0 = std::min(x0, p.x); y0 = std::min(y0, p.y); x1 = std::max(x1, p.x); y1 = std::max(y1, p.y);
        }
        const int w = std::min(size.width, img.width), h = std::min(size.height, img.height);
        int x = cvRound((x0 + x1) / 2.0) - w / 2;
        int y = cvRound((y0 + y1) / 2.0) - h / 2;
        x = std::clamp(x, 0, img.width - w);
        y = std::clamp(y, 0, img.height - h);
        return {cv::Rect(x, y, w, h), s};
    }

    cv::Mat zoomedBackground(const cv::Mat& gray, const Zoom& z) {
        cv::Mat big;
        cv::resize(toBgr(gray)(z.roi), big, cv::Size(), z.s, z.s, cv::INTER_CUBIC);
        return big;
    }

    void dot(cv::Mat& img, const cv::Point& p, const cv::Scalar& c) {
        cv::circle(img, p, 5, {0, 0, 0}, cv::FILLED, cv::LINE_AA);
        cv::circle(img, p, 4, c, cv::FILLED, cv::LINE_AA);
    }

    void label(cv::Mat& img, const std::string& text) {
        cv::putText(img, text, {8, 22}, cv::FONT_HERSHEY_COMPLEX, 0.6, {0, 0, 0}, 1, cv::LINE_AA);
    }

    double rmsOf(const std::vector<double>& r, const std::vector<int>& lab) {
        double s = 0.0; int n = 0;
        for (size_t i = 0; i < r.size(); ++i) if (lab[i] >= 0) { s += r[i] * r[i]; ++n; }
        return n ? std::sqrt(s / n) : 0.0;
    }

    cv::Vec3d axis(const cv::Matx33d& A, int k) { return {A(0, k), A(1, k), A(2, k)}; }

}  // namespace

int writePoseEstimationReport(const std::string& dataDir, const std::string& outDir) {
    const cv::Mat left = loadGray(dataDir + "/" + kLeftFile);
    const cv::Mat right = loadGray(dataDir + "/" + kRightFile);
    if (left.empty() || right.empty()) {
        std::cerr << "writePoseEstimationReport: cannot read images in " << dataDir << "\n";
        return 1;
    }
    std::filesystem::create_directories(outDir);

    Config cfg{};
    const CameraParams& cam = cfg.camera;
    const PoseParams& pp = cfg.pose;
    
    // ---- Steps 1-5 as in main()
    const std::vector<Corner> corners = detectCorners(left, cfg.corners, cfg.stereo.half + 1);
    const std::vector<StereoMatch> ms = matchCorners(left, right, corners, cfg.stereo);
    const std::vector<cv::Point3d> cube = dbScan(ms, cfg.camera, cfg.dbscan);
    std::vector<Plane> faces = fitFaces(cube, cfg.planes);

    // ---- Step 6, piece by piece for the "before" numbers, then the whole step
    const std::vector<int> ransacLabels = faceLabels(cube, faces);       // also fixes the face order
    const CubePose init = initialPose(cube, ransacLabels, faces, pp.edge);
    std::vector<int> finalLabels;
    const CubePose pose = estimatePose(cube, faces, pp, &finalLabels);
    if (!init.valid || !pose.valid) {
        std::cerr << "writePoseEstimationReport: fewer than 2 faces, no pose\n";
        return 1;
    }
    const double rmsBefore = rmsOf(residuals(cube, ransacLabels, init, pp.edge), ransacLabels);
    const int nFaces = static_cast<int>(faces.size());
    std::vector<std::string> names;
    for (const Plane& f : faces) names.push_back(faceName(f.normal));

    // ---- figure, left panel: points by RANSAC face, plane normals from the face centroids
    const Zoom z = zoomAround(cube, cam, left.size(), 30, 1.25);
    cv::Mat before = zoomedBackground(left, z);
    for (size_t i = 0; i < cube.size(); ++i)
        if (ransacLabels[i] >= 0) dot(before, z.pt(project(cube[i], cam)), faceColour(names[ransacLabels[i]]));
    for (int k = 0; k < nFaces; ++k) {
        const cv::Point a = z.pt(project(faces[k].centroid, cam));
        const cv::Point b = z.pt(project(faces[k].centroid + 18.0 * faces[k].normal, cam));
        cv::arrowedLine(before, a, b, {0, 0, 0}, 5, cv::LINE_AA, 0, 0.2);
        cv::arrowedLine(before, a, b, faceColour(names[k]), 3, cv::LINE_AA, 0, 0.2);
    }
    label(before, "After plane fitting");

    // ---- figure, right panel: fitted cube (visible faces filled), re-associated points, cube axes
    cv::Mat after = zoomedBackground(left, z);
    const double h = pp.edge / 2.0;
    auto corner = [&](double sx, double sy, double sz) {                // cube corner in the camera frame
        const cv::Vec3d c = pose.t + h * (sx * axis(pose.A, 0) + sy * axis(pose.A, 1) + sz * axis(pose.A, 2));
        return z.pt(project(cv::Point3d(c[0], c[1], c[2]), cam));
    };
    cv::Mat overlay = after.clone();
    for (int k = 0; k < nFaces; ++k) {                                    // seen face k lies at +h along axis k
        const int u = (k + 1) % 3, v = (k + 2) % 3;
        std::vector<cv::Point> quad;
        for (const auto& [su, sv] : std::vector<std::pair<double, double>>{{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}) {
            double s3[3]; s3[k] = 1; s3[u] = su; s3[v] = sv;
            quad.push_back(corner(s3[0], s3[1], s3[2]));
        }
        cv::fillConvexPoly(overlay, quad, faceColour(names[k]), cv::LINE_AA);
    }
    cv::addWeighted(overlay, 0.28, after, 0.72, 0.0, after);
    for (int a = 0; a < 8; ++a)                                           // edges of the visible faces only
        for (int b = a + 1; b < 8; ++b) {
            const int diff = a ^ b;
            if (diff != 1 && diff != 2 && diff != 4) continue;
            auto sgn = [](int i, int bit) { return (i >> bit) & 1 ? 1.0 : -1.0; };
            bool visible = false;                                         // both corners on a seen face (+h side)
            for (int k = 0; k < nFaces; ++k)
                if (sgn(a, k) > 0 && sgn(b, k) > 0) visible = true;
            if (!visible) continue;
            cv::line(after, corner(sgn(a, 0), sgn(a, 1), sgn(a, 2)), corner(sgn(b, 0), sgn(b, 1), sgn(b, 2)),
                     {0, 220, 255}, 1, cv::LINE_AA);
        }
    for (size_t i = 0; i < cube.size(); ++i)
        if (finalLabels[i] >= 0) dot(after, z.pt(project(cube[i], cam)), faceColour(names[finalLabels[i]]));
    const cv::Point c0 = z.pt(project(cv::Point3d(pose.t[0], pose.t[1], pose.t[2]), cam));
    for (int k = 0; k < nFaces; ++k) {                                    // axes from the centre to the faces
        const cv::Vec3d e = pose.t + 0.9 * pp.edge * axis(pose.A, k);
        const cv::Point c1 = z.pt(project(cv::Point3d(e[0], e[1], e[2]), cam));
        cv::arrowedLine(after, c0, c1, {0, 0, 0}, 5, cv::LINE_AA, 0, 0.15);
        cv::arrowedLine(after, c0, c1, faceColour(names[k]), 3, cv::LINE_AA, 0, 0.15);
    }
    cv::circle(after, c0, 4, {0, 0, 0}, cv::FILLED, cv::LINE_AA);
    label(after, "After pose estimation");
    cv::imwrite(outDir + "/rubik_pose.png", sideBySide(before, after, 10));

    // ---- values
    auto perFace = [&](const std::vector<int>& lab) {
        std::ostringstream t;
        for (int k = 0; k < nFaces; ++k) {
            int n = 0;
            for (int l : lab) if (l == k) ++n;
            t << (k ? " / " : "") << names[k] << " " << n;
        }
        return t.str();
    };
    double minAng = 180, maxAng = 0;                                      // angles between the RANSAC normals
    for (int a = 0; a < nFaces; ++a)
        for (int b = a + 1; b < nFaces; ++b) {
            const double ang = std::acos(std::clamp(faces[a].normal.dot(faces[b].normal), -1.0, 1.0)) * 180.0 / CV_PI;
            minAng = std::min(minAng, ang); maxAng = std::max(maxAng, ang);
        }
    const cv::Matx33d dR = init.A.t() * pose.A;                           // rotation from initial to final pose
    const double turned = std::acos(std::clamp((dR(0, 0) + dR(1, 1) + dR(2, 2) - 1.0) / 2.0, -1.0, 1.0)) * 180.0 / CV_PI;
    const cv::Matx33d AtA = pose.A.t() * pose.A;
    double orth = 0.0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) orth = std::max(orth, std::abs(AtA(i, j) - (i == j ? 1.0 : 0.0)));

    std::ostringstream o;
    o << std::fixed;
    o << "Pose estimation report values (" << kLeftFile << " / " << kRightFile << ")\n"
      << "Parameters: edge " << std::setprecision(1) << pp.edge << " mm, Huber " << pp.huber << " mm, LM iterations <= "
      << pp.lmIterations << ", lambda0 " << std::setprecision(4) << pp.lambda0 << ", re-association tol " << std::setprecision(1)
      << pp.reassignTol << " mm x " << pp.reassignRounds << " rounds, inlier tol " << pp.inlierTol << " mm\n\n"
      << "Cube points: " << cube.size() << ", faces: " << nFaces << "\n"
      << "After plane fitting (RANSAC labels, initial pose):\n"
      << "  points per face: " << perFace(ransacLabels) << "\n"
      << "  RMS point-face distance: " << std::setprecision(2) << rmsBefore << " mm\n"
      << "  angles between the normals: " << std::setprecision(1) << minAng << " .. " << maxAng << " deg\n"
      << "After pose estimation:\n"
      << "  points per face: " << perFace(finalLabels) << "\n"
      << "  RMS point-face distance: " << std::setprecision(2) << pose.rms << " mm, " << pose.inliers << "/" << pose.points
      << " points within " << std::setprecision(1) << pp.inlierTol << " mm\n"
      << "  centre T = (" << pose.t[0] << ", " << pose.t[1] << ", " << pose.t[2] << ") mm\n"
      << "  change from the initial pose: centre " << std::setprecision(2) << cv::norm(pose.t - init.t) << " mm, axes "
      << turned << " deg\n"
      << "  |A^T A - I| max " << std::scientific << std::setprecision(1) << orth << std::fixed << "\n"
      << "  R0 (columns = axes of the faces in the order above):\n";
    for (int i = 0; i < 3; ++i)
        o << "    " << std::setprecision(4) << pose.A(i, 0) << "  " << pose.A(i, 1) << "  " << pose.A(i, 2) << "\n";

    std::cout << o.str();
    std::ofstream(outDir + "/pose_values.txt") << o.str();
    std::cout << "Pose estimation report figures written to " << outDir << "/\n";
    return 0;
}

}  // namespace pe::report


// ============================================================ Pose sequence
// Runs Steps 1-6 on left_NNN.png / right_NNN.png for NNN = first..last and reports the
// relative rotation between consecutive poses (and from the first to the last pose).
#include <cstdio>
#include "../pose/FaceId.hpp"   // cubeRotations(): the 24 rotations of a cube onto itself

namespace pe::report {
namespace {

    // Rotation angle of R in degrees: theta = acos((tr R - 1) / 2)
    double rotationAngleDeg(const cv::Matx33d& R) {
        const double c = (R(0, 0) + R(1, 1) + R(2, 2) - 1.0) / 2.0;
        return std::acos(std::clamp(c, -1.0, 1.0)) * 180.0 / CV_PI;
    }

    // Unit rotation axis of R (from its skew-symmetric part); zero vector if R is ~identity
    cv::Vec3d rotationAxis(const cv::Matx33d& R) {
        const cv::Vec3d w(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
        const double n = cv::norm(w);
        return n > 1e-9 ? w / n : cv::Vec3d(0, 0, 0);
    }

    struct SequenceFrame {
        int index = 0;
        CubePose pose;
        int nFaces = 0;
        // kept for the figure, which is drawn once the face names are known
        cv::Mat left;
        std::vector<cv::Point3d> cube;
        std::vector<Plane> faces;
        std::vector<int> ransacLabels, finalLabels;
        std::string header;                 // "[NNN] ... corners, ... faces"
        std::vector<std::string> names;     // name of face k (= column k of A), same across the sequence
    };

    // Names the faces consistently over the whole sequence. faceName() decides per image from the
    // sign of the normal's x component, so a face that turns through the viewing direction would
    // change name (and colour) between images. Here each face is followed from image to image
    // (the axis closest to it in the previous image, within 45 deg), and the whole track gets the
    // name of its average axis.
    void nameFacesAlongSequence(std::vector<SequenceFrame>& frames) {
        const double minCos = std::cos(45.0 * CV_PI / 180.0);
        std::vector<cv::Vec3d> trackSum;                         // summed axis of every track
        std::vector<std::vector<int>> track(frames.size());     // track id of face k in frame i
        for (size_t i = 0; i < frames.size(); ++i) {
            for (int k = 0; k < frames[i].nFaces; ++k) {
                const cv::Vec3d a = axis(frames[i].pose.A, k);
                int id = -1;
                double best = minCos;
                if (i > 0)
                    for (int j = 0; j < frames[i - 1].nFaces; ++j) {
                        const double c = a.dot(axis(frames[i - 1].pose.A, j));
                        if (c > best) { best = c; id = track[i - 1][j]; }
                    }
                if (id < 0) { id = static_cast<int>(trackSum.size()); trackSum.push_back({0, 0, 0}); }
                track[i].push_back(id);
                trackSum[id] += a;
            }
        }
        for (size_t i = 0; i < frames.size(); ++i) {
            frames[i].names.clear();
            for (int id : track[i]) {
                const cv::Vec3d m = trackSum[id] / cv::norm(trackSum[id]);
                frames[i].names.push_back(faceName({m[0], m[1], m[2]}));
            }
        }
    }

    // Same figure as rubik_pose.png in writePoseEstimationReport (left: faces after plane fitting,
    // right: fitted cube after pose estimation), for one image pair of the sequence.
    cv::Mat drawPoseFigure(const cv::Mat& left, const std::vector<cv::Point3d>& cube, const std::vector<Plane>& faces,
                           const std::vector<int>& ransacLabels, const std::vector<int>& finalLabels,
                           const CubePose& pose, const CameraParams& cam, const PoseParams& pp, const std::string& title,
                           const std::vector<std::string>& names) {
        const int nFaces = static_cast<int>(faces.size());

        // left panel: points by RANSAC face, plane normals from the face centroids
        const Zoom z = zoomAround(cube, cam, left.size(), 30, 1.25);
        cv::Mat before = zoomedBackground(left, z);
        for (size_t i = 0; i < cube.size(); ++i)
            if (ransacLabels[i] >= 0) dot(before, z.pt(project(cube[i], cam)), faceColour(names[ransacLabels[i]]));
        for (int k = 0; k < nFaces; ++k) {
            const cv::Point a = z.pt(project(faces[k].centroid, cam));
            const cv::Point b = z.pt(project(faces[k].centroid + 18.0 * faces[k].normal, cam));
            cv::arrowedLine(before, a, b, {0, 0, 0}, 5, cv::LINE_AA, 0, 0.2);
            cv::arrowedLine(before, a, b, faceColour(names[k]), 3, cv::LINE_AA, 0, 0.2);
        }
        label(before, title + ": after plane fitting");

        // right panel: fitted cube (visible faces filled), re-associated points, cube axes
        cv::Mat after = zoomedBackground(left, z);
        const double h = pp.edge / 2.0;
        auto corner = [&](double sx, double sy, double sz) {
            const cv::Vec3d c = pose.t + h * (sx * axis(pose.A, 0) + sy * axis(pose.A, 1) + sz * axis(pose.A, 2));
            return z.pt(project(cv::Point3d(c[0], c[1], c[2]), cam));
        };
        cv::Mat overlay = after.clone();
        for (int k = 0; k < nFaces; ++k) {
            const int u = (k + 1) % 3, v = (k + 2) % 3;
            std::vector<cv::Point> quad;
            for (const auto& [su, sv] : std::vector<std::pair<double, double>>{{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}) {
                double s3[3]; s3[k] = 1; s3[u] = su; s3[v] = sv;
                quad.push_back(corner(s3[0], s3[1], s3[2]));
            }
            cv::fillConvexPoly(overlay, quad, faceColour(names[k]), cv::LINE_AA);
        }
        cv::addWeighted(overlay, 0.28, after, 0.72, 0.0, after);
        for (int a = 0; a < 8; ++a)
            for (int b = a + 1; b < 8; ++b) {
                const int diff = a ^ b;
                if (diff != 1 && diff != 2 && diff != 4) continue;
                auto sgn = [](int i, int bit) { return (i >> bit) & 1 ? 1.0 : -1.0; };
                bool visible = false;
                for (int k = 0; k < nFaces; ++k)
                    if (sgn(a, k) > 0 && sgn(b, k) > 0) visible = true;
                if (!visible) continue;
                cv::line(after, corner(sgn(a, 0), sgn(a, 1), sgn(a, 2)), corner(sgn(b, 0), sgn(b, 1), sgn(b, 2)),
                         {0, 220, 255}, 1, cv::LINE_AA);
            }
        for (size_t i = 0; i < cube.size(); ++i)
            if (finalLabels[i] >= 0) dot(after, z.pt(project(cube[i], cam)), faceColour(names[finalLabels[i]]));
        const cv::Point c0 = z.pt(project(cv::Point3d(pose.t[0], pose.t[1], pose.t[2]), cam));
        for (int k = 0; k < nFaces; ++k) {
            const cv::Vec3d e = pose.t + 0.9 * pp.edge * axis(pose.A, k);
            const cv::Point c1 = z.pt(project(cv::Point3d(e[0], e[1], e[2]), cam));
            cv::arrowedLine(after, c0, c1, {0, 0, 0}, 5, cv::LINE_AA, 0, 0.15);
            cv::arrowedLine(after, c0, c1, faceColour(names[k]), 3, cv::LINE_AA, 0, 0.15);
        }
        cv::circle(after, c0, 4, {0, 0, 0}, cv::FILLED, cv::LINE_AA);
        label(after, title + ": after pose estimation");
        return sideBySide(before, after, 10);
    }

}  // namespace

int writePoseSequenceReport(const std::string& dataDir, const std::string& outDir, int first, int last) {
    std::filesystem::create_directories(outDir);
    Config cfg{};
    const std::vector<cv::Matx33d> sym = cubeRotations();

    std::ostringstream o;
    o << std::fixed;
    o << "Pose sequence report (images " << first << ".." << last << " in " << dataDir << ")\n"
      << "Relative rotation between consecutive poses: dR = A_next * A_prev^T (camera frame),\n"
      << "angle = acos((trace(dR) - 1) / 2). 'raw' uses the face order as estimated; 'min. over cube symmetry'\n"
      << "takes the smallest angle over the 24 relabellings of the cube axes, in case the face order changed.\n\n";

    // ---- Steps 1-6 for every image pair
    std::vector<SequenceFrame> frames;
    for (int k = first; k <= last; ++k) {
        char num[8];
        std::snprintf(num, sizeof(num), "%03d", k);
        const std::string lf = "left_" + std::string(num) + ".png", rf = "right_" + std::string(num) + ".png";
        const cv::Mat left = loadGray(dataDir + "/" + lf);
        const cv::Mat right = loadGray(dataDir + "/" + rf);
        if (left.empty() || right.empty()) {
            o << "[" << num << "] cannot read " << lf << " / " << rf << ", skipped\n";
            continue;
        }

        const std::vector<Corner> corners = detectCorners(left, cfg.corners, cfg.stereo.half + 1);
        const std::vector<StereoMatch> ms = matchCorners(left, right, corners, cfg.stereo);
        const std::vector<cv::Point3d> cube = dbScan(ms, cfg.camera, cfg.dbscan);
        std::vector<Plane> faces = fitFaces(cube, cfg.planes);

        o << "[" << num << "] " << corners.size() << " corners, " << ms.size() << " matches, " << cube.size()
          << " cube points, " << faces.size() << " faces";
        if (faces.size() < 2) { o << " -> no pose (fewer than 2 faces), skipped\n"; continue; }

        const std::vector<int> ransacLabels = faceLabels(cube, faces);   // also fixes the face order (as in the report)
        std::vector<int> finalLabels;
        const CubePose pose = estimatePose(cube, faces, cfg.pose, &finalLabels);
        if (!pose.valid) { o << " -> no pose, skipped\n"; continue; }

        std::ostringstream h;
        h << std::fixed << "[" << num << "] " << corners.size() << " corners, " << ms.size() << " matches, "
          << cube.size() << " cube points, " << faces.size() << " faces";
        SequenceFrame f;
        f.index = k; f.pose = pose; f.nFaces = static_cast<int>(faces.size());
        f.left = left; f.cube = cube; f.faces = faces; f.ransacLabels = ransacLabels; f.finalLabels = finalLabels;
        f.header = h.str();
        frames.push_back(std::move(f));
        o << " -> pose found\n";
    }

    // ---- consistent face names, then the figures and the per-image values
    nameFacesAlongSequence(frames);
    o << "\nPoses (face names are kept the same for a face across the sequence):\n";
    for (const SequenceFrame& f : frames) {
        char num[8];
        std::snprintf(num, sizeof(num), "%03d", f.index);
        const std::string figName = "rubik_pose_" + std::string(num) + ".png";
        cv::imwrite(outDir + "/" + figName, drawPoseFigure(f.left, f.cube, f.faces, f.ransacLabels, f.finalLabels,
                                                           f.pose, cfg.camera, cfg.pose, num, f.names));
        const CubePose& pose = f.pose;
        o << f.header << ", RMS " << std::setprecision(2) << pose.rms << " mm, " << pose.inliers << "/" << pose.points << " inliers\n"
          << "      figure: " << figName << "\n"
          << "      centre T = (" << std::setprecision(1) << pose.t[0] << ", " << pose.t[1] << ", " << pose.t[2] << ") mm\n"
          << "      A (columns = cube axes: ";
        for (int c = 0; c < 3; ++c)
            o << (c < f.nFaces ? f.names[c] : std::string("cross product")) << (c < 2 ? ", " : "):\n");
        for (int i = 0; i < 3; ++i)
            o << "        " << std::setprecision(4) << std::setw(8) << pose.A(i, 0) << "  " << std::setw(8) << pose.A(i, 1)
              << "  " << std::setw(8) << pose.A(i, 2) << "\n";
    }

    // ---- relative rotations
    auto compare = [&](const SequenceFrame& a, const SequenceFrame& b) {
        const cv::Matx33d dR = b.pose.A * a.pose.A.t();
        const double raw = rotationAngleDeg(dR);
        const cv::Vec3d ax = rotationAxis(dR);
        double best = 1e9;
        for (const cv::Matx33d& G : sym) best = std::min(best, rotationAngleDeg(b.pose.A * G * a.pose.A.t()));

        char hdr[32];
        std::snprintf(hdr, sizeof(hdr), "%03d -> %03d", a.index, b.index);
        o << "  " << hdr << ": raw " << std::setprecision(2) << std::setw(7) << raw << " deg, min. over cube symmetry "
          << std::setw(6) << best << " deg";
        if (raw - best > 1.0) o << "  (face order changed)";
        o << "\n      axis (camera frame) = (" << std::setprecision(3) << ax[0] << ", " << ax[1] << ", " << ax[2] << ")"
          << ", per-axis angles = ";
        for (int c = 0; c < 3; ++c) {
            const double d = std::clamp(axis(a.pose.A, c).dot(axis(b.pose.A, c)), -1.0, 1.0);
            o << std::setprecision(2) << std::acos(d) * 180.0 / CV_PI << (c < 2 ? " / " : " deg");
        }
        o << ", centre moved " << std::setprecision(1) << cv::norm(b.pose.t - a.pose.t) << " mm\n";
    };

    o << "\nRelative rotations between consecutive poses:\n";
    if (frames.size() < 2) o << "  fewer than 2 valid poses, nothing to compare\n";
    for (size_t i = 1; i < frames.size(); ++i) compare(frames[i - 1], frames[i]);
    if (frames.size() > 2) {
        o << "First to last:\n";
        compare(frames.front(), frames.back());
    }

    std::cout << o.str();
    std::ofstream(outDir + "/pose_sequence_values.txt") << o.str();
    std::cout << "Pose sequence report written to " << outDir << "/\n";
    return frames.size() >= 2 ? 0 : 1;
}

}  // namespace pe::report


// ======================================================================= Step 7: face identification
namespace pe::report {
namespace {

    // Display colour (BGR) of a sticker colour letter
    cv::Scalar stickerColour(char c) {
        switch (c) {
            case 'W': return {245, 245, 245};
            case 'Y': return {0, 215, 255};
            case 'R': return {30, 30, 215};
            case 'O': return {0, 140, 255};
            case 'G': return {50, 170, 40};
            default:  return {210, 110, 20};   // 'B'
        }
    }

    cv::Point3d toPoint(const cv::Vec3d& v) { return {v[0], v[1], v[2]}; }

}  // namespace

int writeFaceIdReport(const std::string& dataDir, const std::string& outDir, const Config& cfg, const std::string& picture) {
    const cv::Mat left = loadGray(dataDir + "/left_" + picture);
    const cv::Mat right = loadGray(dataDir + "/right_" + picture);
    if (left.empty() || right.empty()) {
        std::cerr << "writeFaceIdReport: cannot read images in " << dataDir << "\n";
        return 1;
    }
    std::filesystem::create_directories(outDir);

    
    const CameraParams& cam = cfg.camera;
    FaceIdParams fp;
    fp.modelPath = dataDir + "/rubik_model.json";

    //cfg.planes.iterations = 500;
    //cfg.dbscan.minDist = 25;

    // ---- Steps 1-6 as in main()
    const std::vector<Corner> corners = detectCorners(left, cfg.corners, cfg.stereo.half + 1);
    const std::vector<StereoMatch> ms = matchCorners(left, right, corners, cfg.stereo);
    const std::vector<cv::Point3d> cube = dbScan(ms, cfg.camera, cfg.dbscan);
    std::vector<Plane> faces = fitFaces(cube, cfg.planes);
    faceLabels(cube, faces);                                             // same face order as the columns of A
    std::vector<int> labels;
    const CubePose pose = estimatePose(cube, faces, cfg.pose, &labels);
    const int nFaces = static_cast<int>(faces.size());
    if (!pose.valid) {
        std::cerr << "writeFaceIdReport: fewer than 2 faces, no pose\n";
        return 1;
    }

    // ---- Step 7
    CubeModel model;
    if (!loadModel(fp.modelPath, model)) {
        std::cerr << "writeFaceIdReport: cannot read " << fp.modelPath << "\n";
        return 1;
    }
    const std::vector<cv::Matx33d> rots = cubeRotations();
    const std::vector<std::vector<int>> perm = stickerPermutations(rots, model.centres);
    std::vector<double> scores;
    int gBest = -1;
    const Orientation o = identifyFaces(left, pose, nFaces, model, rots, perm, cam, fp, &scores, &gBest);
    if (gBest < 0) {
        std::cerr << "writeFaceIdReport: too few visible stickers\n";
        return 1;
    }

    // the measurement behind the result, at the chosen centre
    CubePose shifted = pose;
    shifted.t = o.t;
    std::vector<int> index;
    const std::vector<Slot> slots = visibleSlots(model.centres, shifted, model.edge, fp.minCos, index);
    const std::vector<double> b = sampleBrightness(left, slots, cam, fp.windowFrac);
    const std::vector<double> zs = zScorePerFace(b, slots);

    // ---- figure: 3D points by face, fitted cube, model stickers in their colours, model axes
    std::vector<cv::Point3d> all;
    for (const StereoMatch& m : ms) all.push_back(triangulate(m, cam));
    const Zoom z = zoomFixed(cube, cam, left.size(), {440, 470}, 1.25);   // same size for every pair
    cv::Mat img = zoomedBackground(left, z);
    const cv::Rect frame(0, 0, img.cols, img.rows);

    std::vector<std::string> names;
    for (const Plane& f : faces) names.push_back(faceName(f.normal));
    auto star = [&](const cv::Point3d& P, const cv::Scalar& c) {
        const cv::Point p = z.pt(project(P, cam));
        if (frame.contains(p)) cv::drawMarker(img, p, c, cv::MARKER_STAR, 9, 2, cv::LINE_AA);
    };
    for (const cv::Point3d& P : all) {                                    // points not on the cube: grey
        bool onCube = false;
        for (const cv::Point3d& Q : cube) if (cv::norm(P - Q) < 1e-9) { onCube = true; break; }
        if (!onCube) star(P, {110, 110, 110});
    }
    for (size_t i = 0; i < cube.size(); ++i)
        star(cube[i], labels[i] >= 0 ? faceColour(names[labels[i]]) : cv::Scalar(110, 110, 110));

    // cube wireframe: edges of the faces that point towards the camera
    const double h = model.edge / 2.0;
    auto cornerPt = [&](int i) {                                          // corner i: bit k = sign along axis k
        cv::Vec3d c = o.t;
        for (int k = 0; k < 3; ++k) c += ((i >> k) & 1 ? h : -h) * col(o.R, k);
        return z.pt(project(toPoint(c), cam));
    };
    bool faceVisible[3][2];
    for (int k = 0; k < 3; ++k)
        for (int s = 0; s < 2; ++s) {
            const cv::Vec3d n = (s ? 1.0 : -1.0) * col(o.R, k);
            const cv::Vec3d centre = o.t + h * n;
            faceVisible[k][s] = n.dot(-centre) > 0.0;
        }
    for (int a = 0; a < 8; ++a)
        for (int c = a + 1; c < 8; ++c) {
            const int diff = a ^ c;
            if (diff != 1 && diff != 2 && diff != 4) continue;            // not an edge
            bool visible = false;                                         // edge lies on a visible face
            for (int k = 0; k < 3; ++k)
                if (!(diff >> k & 1) && faceVisible[k][a >> k & 1]) visible = true;
            if (visible) cv::line(img, cornerPt(a), cornerPt(c), {0, 230, 255}, 2, cv::LINE_AA);
        }

    // model stickers that face the camera, in the colour the chosen rotation gives them
    int shown = 0;
    for (size_t i = 0; i < model.centres.size(); ++i) {
        const cv::Vec3d& m = model.centres[i];
        cv::Vec3d n(0, 0, 0);
        for (int k = 0; k < 3; ++k) if (std::abs(std::abs(m[k]) - h) < 1e-6) n[k] = m[k] > 0 ? 1.0 : -1.0;
        const cv::Vec3d p = o.R * m + o.t;
        if ((o.R * n).dot(-p / cv::norm(p)) <= fp.minCos) continue;
        const cv::Point q = z.pt(project(toPoint(p), cam));
        cv::circle(img, q, 9, {0, 0, 0}, cv::FILLED, cv::LINE_AA);
        cv::circle(img, q, 7, stickerColour(model.colours[i]), cv::FILLED, cv::LINE_AA);
        ++shown;
    }

    // model axes from the centre: x red, y green, z blue
    const cv::Point c0 = z.pt(project(toPoint(o.t), cam));
    const cv::Scalar axisColour[3] = {{0, 0, 230}, {0, 200, 0}, {230, 60, 0}};
    for (int k = 0; k < 3; ++k) {
        const cv::Point c1 = z.pt(project(toPoint(o.t + 1.1 * model.edge * col(o.R, k)), cam));
        cv::arrowedLine(img, c0, c1, {0, 0, 0}, 5, cv::LINE_AA, 0, 0.12);
        cv::arrowedLine(img, c0, c1, axisColour[k], 3, cv::LINE_AA, 0, 0.12);
    }
    std::ostringstream lab;
    lab << std::fixed << std::setprecision(2) << "Best rotation: score " << o.best << " (second " << o.second << ")";
    label(img, lab.str());
    //cv::imwrite(outDir + "/rubik_face_id.png", img);
    cv::imwrite(outDir + "/rubik_face_id_" + picture, img);

    // ---- values
    std::vector<double> sorted = scores;
    std::sort(sorted.rbegin(), sorted.rend());
    const char* modelFaces[6] = {"R (+x)", "L (-x)", "U (+y)", "D (-y)", "F (+z)", "B (-z)"};
    std::ostringstream o2;
    o2 << std::fixed;
    o2 << "Face identification report values (" << kLeftFile << " / " << kRightFile << ")\n"
       << "Parameters: visibility cos > " << std::setprecision(2) << fp.minCos << ", window radius "
       << fp.windowFrac << " x sticker, shift range +-" << std::setprecision(0) << fp.shiftRange
       << " mm, min margin " << std::setprecision(2) << fp.minMargin << "\n\n"
       << "Faces from step 6: " << nFaces << (nFaces == 2 ? " (centre searched along the unseen axis)" : "") << "\n"
       << "Visible stickers used: " << o.visible << ", drawn: " << shown << "\n"
       << "Window radius at the cube centre: "
       << std::max(2L, std::lround(fp.windowFrac * 19.0 * cam.fx / o.t[2])) << " px\n"
       << "Scores: best " << std::setprecision(3) << sorted[0] << ", second " << sorted[1] << ", third " << sorted[2]
       << ", margin " << sorted[0] - sorted[1] << (o.valid ? " (valid)" : " (NOT valid: below min margin)") << "\n"
       << "Centre shift by the sticker pattern: " << std::setprecision(1) << cv::norm(o.t - pose.t) << " mm\n"
       << "Centre t = (" << o.t[0] << ", " << o.t[1] << ", " << o.t[2] << ") mm\n";

    o2 << "Model faces towards the camera:";
    for (int k = 0; k < 3; ++k)
        for (int s = 0; s < 2; ++s) {
            const cv::Vec3d n = (s == 0 ? 1.0 : -1.0) * col(o.R, k);     // model face normal, camera frame
            const cv::Vec3d centre = o.t + h * n;
            if (n.dot(-centre) > fp.minCos * cv::norm(centre)) o2 << " " << modelFaces[2 * k + s];
        }
    o2 << "\n";

    // mean standardised brightness per predicted IR class: should be ordered bright > medium > dark
    double zSum[3] = {0, 0, 0};
    int zN[3] = {0, 0, 0};
    for (size_t v = 0; v < slots.size(); ++v) {
        if (std::isnan(zs[v])) continue;
        const int c = irClass(model.colours[perm[gBest][index[v]]]);
        zSum[c] += zs[v]; ++zN[c];
    }
    o2 << "Mean z per predicted IR class: bright (W,Y) " << std::setprecision(2) << (zN[2] ? zSum[2] / zN[2] : 0.0)
       << " [" << zN[2] << "], medium (R,O) " << (zN[1] ? zSum[1] / zN[1] : 0.0) << " [" << zN[1]
       << "], dark (G,B) " << (zN[0] ? zSum[0] / zN[0] : 0.0) << " [" << zN[0] << "]\n";
    o2 << "R (model -> camera):\n";
    for (int i = 0; i < 3; ++i)
        o2 << "    " << std::setprecision(4) << o.R(i, 0) << "  " << o.R(i, 1) << "  " << o.R(i, 2) << "\n";

    std::cout << o2.str();
    std::ofstream(outDir + "/face_id_values.txt") << o2.str();
    std::cout << "Face identification report written to " << outDir << "/\n";
    return 0;
    }

}  // namespace pe::report
