#pragma once
// CubeSat model from the measured CAD (data/DTU_CubeSat.STL). Python: cubesat_model.py
//
// Everything is in mm, in the MODEL frame = STL axes with the origin at the bounding-box centre.
// What is derived from the STL:
//   - outer face planes: for each of the 6 directions +-X, +-Y, +-Z the offset of the largest flat
//     area near the outside (the plate surface where the stereo points land)
//   - half extents of the body
//   - sharp edges: mesh edges where the two triangles meet at more than 35 deg, sampled every mm,
//     with the two adjacent triangle normals (for back-face culling)
//   - surface samples (about 1 per mm^2) for the z-buffer and the nearest-surface search
//   - docking target: centre + outward normal of the rectangular pocket on the -X face
// Faces of the real satellite: -X docking face, +X plate with 4 holes, +Y top PCB, -Y solar panel,
// +Z PCB side, -Z plate with the round window. Y is the rail axis (113.4 mm).

#include <string>
#include <vector>
#include <opencv2/core.hpp>

namespace pe {

    // One outer plate of the body: the plane { x : normal . x = offset }
    struct SatFace {
        int axis = 0;                // 0, 1, 2 = X, Y, Z of the model
        int sign = 1;                // +1 or -1
        std::string name;
        cv::Vec3d normal;            // outward unit normal = sign * e_axis
        double offset = 0;           // mm from the model origin
    };

    // Surface samples sorted into cubic voxels, so that the nearest sample of a point is found by
    // looking only into the 27 voxels around it.
    struct VoxelGrid {
        cv::Vec3d lo;                // corner of voxel (0, 0, 0)
        double size = 4.0;           // mm
        int dims[3] = { 0, 0, 0 };
        std::vector<int> start;      // voxel key -> first position in `order` (size = number of voxels + 1)
        std::vector<int> order;      // surface sample indices, sorted by voxel key
    };

    struct CubeSatModel {
        cv::Vec3d centreStl;         // bounding-box centre in STL coordinates
        cv::Vec3d size, half;        // extents and half extents of the body
        std::vector<SatFace> faces;  // +X, -X, +Y, -Y, +Z, -Z  (index = 2 * axis + (sign < 0))

        // sharp CAD edges, one entry per sample
        std::vector<cv::Vec3d> edgePts;      // position
        std::vector<cv::Vec3d> edgeDir;      // unit direction of the edge
        std::vector<cv::Vec3d> edgeNrm1;     // normals of the two triangles that meet at the edge
        std::vector<cv::Vec3d> edgeNrm2;
        std::vector<double> edgeLen;         // mm of CAD edge that the sample stands for
        std::vector<char> feature;           // 1 = inside a face (pocket, holes, chips), 0 = box outline
        int nSharpEdges = 0;

        // surface samples with the normal of their triangle
        std::vector<cv::Vec3d> surface;
        std::vector<cv::Vec3d> surfaceNrm;
        VoxelGrid vox;

        // docking interface
        cv::Vec3d dockPoint;         // centre of the pocket opening
        cv::Vec3d dockNormal;        // outward normal of the docking face
        double dockSize[2] = { 0, 0 };   // pocket size along Y and Z

        int nTriangles = 0;
    };

    // Reads a binary STL and builds everything above. Returns false (and fills `error`) if the file
    // cannot be read or is not a binary STL.
    bool buildCubeSatModel(const std::string& stlPath, CubeSatModel& model, std::string* error = nullptr);

    // Sorts model.surface into voxels of `size` mm (called by buildCubeSatModel)
    void buildVoxels(CubeSatModel& model, double size);

    // Index of the model face with outward normal sign * e_axis
    inline int faceIndex(int axis, int sign) { return 2 * axis + (sign < 0 ? 1 : 0); }

}  // namespace pe
