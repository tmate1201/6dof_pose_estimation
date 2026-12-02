#pragma once
#include <string>

namespace pe::report {
    int writeFeatureDetectionReport(const std::string& dataDir, const std::string& outDir);
    int writeStereoCorrespondenceReport(const std::string& dataDir, const std::string& outDir);
    int writeTriangulationReport(const std::string& dataDir, const std::string& outDir);
    int writePlaneFittingReport(const std::string& dataDir, const std::string& outDir);
    int writePoseEstimationReport(const std::string& dataDir, const std::string& outDir);
    int writeFaceIdReport(const std::string& dataDir, const std::string& outDir);
    int writePoseSequenceReport(const std::string& dataDir, const std::string& outDir, int first = 26, int last = 30);
} 
