#pragma once
#include <string>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "../config/Config.hpp"
#include "../features/Harris.hpp"
#include "../features/ShiTomasi.hpp"
#include "../stereo/StereoMatcher.hpp"
#include "../reconstruction/Triangulation.hpp"
#include "../reconstruction/Object_isolation.hpp" 
#include "../reconstruction/PlaneFit.hpp"  
#include "../pose/CubePose.hpp"       

namespace pe::report {
    int writeFeatureDetectionReport(const std::string& dataDir, const std::string& outDir);
    int writeStereoCorrespondenceReport(const std::string& dataDir, const std::string& outDir);
    int writeTriangulationReport(const std::string& dataDir, const std::string& outDir);
    int writePlaneFittingReport(const std::string& dataDir, const std::string& outDir);
    int writePoseEstimationReport(const std::string& dataDir, const std::string& outDir);
    int writeFaceIdReport(const std::string& dataDir, const std::string& outDir, const Config& cfg, const std::string& picture);
    int writePoseSequenceReport(const std::string& dataDir, const std::string& outDir, int first = 26, int last = 30);
} 
