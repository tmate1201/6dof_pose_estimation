#pragma once
// R = det(M) - k * tr(M)^2
#include <vector>
#include <opencv2/core.hpp>
#include "../config/Config.hpp"
#include "../core/Types.hpp"
#include "ShiTomasi.hpp"   // Gradients, StructureTensor, sobelGradients, structureTensor, pickCorners

namespace pe {

    cv::Mat harrisResponse(const StructureTensor& m, double k);
    std::vector<Corner> detectCornersHarris(const cv::Mat& gray, const CornerParams& p, int border, cv::Mat* scoreOut = nullptr);

} 
