#pragma once
#include <vector>
#include <opencv2/core.hpp>
#include "../config/Config.hpp"
#include "../core/Types.hpp"

namespace pe {

    struct Gradients {
        cv::Mat Ix, Iy;
    };

    struct StructureTensor {
        cv::Mat Mxx, Myy, Mxy;   // window sums of Ix*Ix, Iy*Iy, Ix*Iy
    };

    Gradients sobelGradients(const cv::Mat& gray);
    StructureTensor structureTensor(const Gradients& g, int window);

    cv::Mat minEigenvalue(const StructureTensor& m);
    std::vector<Corner> pickCorners(const cv::Mat& score, const CornerParams& p, int border);

    std::vector<Corner> detectCorners(const cv::Mat& gray, const CornerParams& p, int border, cv::Mat* scoreOut = nullptr);
} 
