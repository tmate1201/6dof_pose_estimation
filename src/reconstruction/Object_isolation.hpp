#pragma once
#include <opencv2/opencv.hpp>
#include <numeric>
#include "../core/Types.hpp"
#include "Triangulation.hpp"
#include "../config/Config.hpp"

namespace pe {
	std::vector<int> rangeQuery(std::vector<cv::Point3d>& points, int index, double eps);
	std::vector<cv::Point3d> dbScan(const std::vector<pe::StereoMatch>& matches, const CameraParams& cam, const DbScanParams& dbscan);
}
