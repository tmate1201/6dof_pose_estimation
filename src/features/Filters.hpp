#pragma once
#include <opencv2/core.hpp>

namespace pe {

	cv::Mat sobelX();   // [-1 0 1; -2 0 2; -1 0 1]
	cv::Mat sobelY();   // transpose of sobelX

	// out(y, x) = sum_ij k(i, j) * img(y + i - ry, x + j - rx)
	cv::Mat filter2d(const cv::Mat& img, const cv::Mat& kernel);

	// Maximum over a size x size window
	cv::Mat maxFilter(const cv::Mat& img, int size);

}
