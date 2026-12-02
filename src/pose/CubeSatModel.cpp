#include "CubeSatModel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <tuple>

namespace pe {

    namespace {

        // settings
        const double kEdgeAngleDeg = 35.0;    // dihedral angle above which a mesh edge counts as a real edge
        const double kEdgeStep = 1.0;         // mm between edge samples
        const double kMinEdgeLen = 0.3;       // mm, shorter sharp edges (tessellation noise) are ignored
        const double kFeatureMargin = 8.0;    // mm, edge samples closer than this to two outer faces = box outline
        const double kSurfArea = 1.0;         // mm^2 per surface sample
        const double kPlaneDepth = 8.0;       // mm, a plate lies within this distance of the outermost point
        const double kVoxel = 4.0;            // mm, voxel size of the nearest-surface search
        const double kPi = 3.14159265358979323846;

        // docking pocket, measured on the STL (STL coordinates, before centring)
        const cv::Vec3d kDockStl(1.6, 67.05, 52.0);
        const cv::Vec3d kDockNormal(-1.0, 0.0, 0.0);
        const double kDockSize[2] = { 62.1, 21.4 };   // mm, along Y and Z

        const char* kFaceNames[6] = { "+X 4holes", "-X dock", "+Y top PCB", "-Y solar", "+Z PCB side", "-Z round window" };

        struct Triangle {
            cv::Vec3d v[3];
            cv::Vec3d n;         // unit normal, recomputed from the vertices
            double area = 0;
        };

        // Binary STL: 80 byte header, uint32 triangle count, then 50 bytes per triangle
        // (normal 3 x float32, 3 vertices x 3 x float32, uint16 attribute).
        bool readStl(const std::string& path, std::vector<Triangle>& tris, std::string* error) {
            std::ifstream f(path, std::ios::binary);
            if (!f) {
                if (error) *error = "cannot open " + path;
                return false;
            }
            const std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            if (data.size() < 84) {
                if (error) *error = path + " is too short for an STL file";
                return false;
            }
            const std::string head(data.begin(), data.begin() + std::min<size_t>(400, data.size()));
            if (head.compare(0, 5, "solid") == 0 && head.find("facet") != std::string::npos) {
                if (error) *error = path + " is an ASCII STL, export it as binary";
                return false;
            }
            std::uint32_t n = 0;
            std::memcpy(&n, data.data() + 80, 4);
            if (data.size() < 84 + static_cast<size_t>(n) * 50) {
                if (error) *error = path + " is cut off";
                return false;
            }
            tris.resize(n);

            for (std::uint32_t i = 0; i < n; ++i) {
                float rawCoords[9];

                //There is an 80 byte header + 4 byte triangle count, a single triangle is 50 byte size
                std::memcpy(rawCoords, data.data() + 84 + static_cast<size_t>(i) * 50 + 12, sizeof(rawCoords));   // skip the stored normal 12 byte

                Triangle& tri = tris[i];
                tri.v[0] = cv::Vec3d(rawCoords[0], rawCoords[1], rawCoords[2]);
                tri.v[1] = cv::Vec3d(rawCoords[3], rawCoords[4], rawCoords[5]);
                tri.v[2] = cv::Vec3d(rawCoords[6], rawCoords[7], rawCoords[8]);

                const cv::Vec3d c = (tri.v[1] - tri.v[0]).cross(tri.v[2] - tri.v[0]);
                tri.area = 0.5 * cv::norm(c); // 1/2*a*b*sin(alpha)
                tri.n = c / (2.0 * tri.area + 1e-12);
            }
            return true;
        }

        // Offset of the outer plate of each of the 6 faces (STL coordinates). Among the triangles whose
        // normal points along the direction and that lie within kPlaneDepth of the outermost point,
        // the plane offset carrying the largest total area wins (1/10 mm bins).
        void facePlanes(const std::vector<Triangle>& tris, const cv::Vec3d& lo, const cv::Vec3d& hi, double planes[3][2]) {
            for (int axis = 0; axis < 3; ++axis)
                for (int side = 0; side < 2; ++side) {

                    const double s = side == 0 ? 1.0 : -1.0;
                    const double outer = s > 0 ? hi[axis] : lo[axis];
                    std::map<long long, double> areaBySlice;                    // offset in 1/10 mm -> area

                    for (const Triangle& tri : tris) {
                        if (tri.n[axis] * s <= 0.999) //Skip if the triangles dont face this direction
                            continue;

                        // Skip if the triangle is too deep in the box
                        const double centerCoord = (tri.v[0][axis] + tri.v[1][axis] + tri.v[2][axis]) / 3.0;
                        if (std::abs(centerCoord - outer) >= kPlaneDepth)
                            continue;


                        const long long sliceKey = static_cast<long long>(std::nearbyint(centerCoord * 10));
                        areaBySlice[sliceKey] += tri.area;
                    }

                    double best = -1.0;
                    double offset = outer;

                    for (const auto& kv : areaBySlice)
                        if (kv.second > best) {
                            best = kv.second;
                            offset = kv.first / 10.0;
                        }
                    planes[axis][side] = offset;
                }
        }

        struct Segment {
            cv::Vec3d a, b;      // end points
            cv::Vec3d n1, n2;    // normals of the two triangles
        };

        // An STL file stores the 3 corners of every triangle separately, so neighbouring triangles repeat
        // the same vertex. Corners are "welded" together by rounding them to a fine grid.
        const double kWeldGridPerMm = 1000.0;     // corners are rounded to 1/1000 mm
        const int kSidesPerTriangle = 3;

        // A corner rounded to the weld grid: two corners with the same key are the same mesh vertex
        typedef std::array<long long, 3> VertexKey;

        VertexKey weldKey(const cv::Vec3d& p) {
            return { static_cast<long long>(std::nearbyint(p[0] * kWeldGridPerMm)),
                     static_cast<long long>(std::nearbyint(p[1] * kWeldGridPerMm)),
                     static_cast<long long>(std::nearbyint(p[2] * kWeldGridPerMm)) };
        }

        cv::Vec3d keyToPoint(const VertexKey& key) {
            return cv::Vec3d(key[0] / kWeldGridPerMm, key[1] / kWeldGridPerMm, key[2] / kWeldGridPerMm);
        }

        // One side of one triangle. The end points are stored in a fixed order (from < to), so the two
        // triangles that share a side give exactly the same pair.
        struct TriangleSide {
            VertexKey from, to;
            int triangle;          // index into tris
        };

        TriangleSide makeSide(const VertexKey& p, const VertexKey& q, int triangle) {
            return p < q ? TriangleSide{ p, q, triangle } : TriangleSide{ q, p, triangle };
        }

        bool sameSide(const TriangleSide& x, const TriangleSide& y) {
            return x.from == y.from && x.to == y.to;
        }

        bool sideComesFirst(const TriangleSide& x, const TriangleSide& y) {
            return std::tie(x.from, x.to) < std::tie(y.from, y.to);
        }

        // The three sides of every triangle
        std::vector<TriangleSide> triangleSides(const std::vector<Triangle>& tris) {
            std::vector<TriangleSide> sides;
            sides.reserve(tris.size() * kSidesPerTriangle);

            for (size_t t = 0; t < tris.size(); ++t) {
                const VertexKey a = weldKey(tris[t].v[0]);
                const VertexKey b = weldKey(tris[t].v[1]);
                const VertexKey c = weldKey(tris[t].v[2]);
                const int id = static_cast<int>(t);

                sides.push_back(makeSide(a, b, id));
                sides.push_back(makeSide(b, c, id));
                sides.push_back(makeSide(c, a, id));
            }
            return sides;
        }

        // True if the two faces meet at more than kEdgeAngleDeg (a visible edge, not a flat surface)
        bool isSharp(const cv::Vec3d& normal1, const cv::Vec3d& normal2) {
            const double cosLimit = std::cos(kEdgeAngleDeg * kPi / 180.0);
            return normal1.dot(normal2) < cosLimit;
        }

        // Mesh edges where the two triangles meet at more than kEdgeAngleDeg.
        // Every side of a closed mesh belongs to exactly two triangles. After sorting all triangle sides,
        // those two copies are next to each other, so one pass over neighbouring sides finds every edge.
        std::vector<Segment> sharpEdges(const std::vector<Triangle>& tris) {
            std::vector<TriangleSide> sides = triangleSides(tris);
            std::stable_sort(sides.begin(), sides.end(), sideComesFirst);

            std::vector<Segment> edges;
            for (size_t i = 0; i + 1 < sides.size(); ++i) {
                const TriangleSide& side1 = sides[i];
                const TriangleSide& side2 = sides[i + 1];

                if (!sameSide(side1, side2))          // not the same mesh edge
                    continue;

                const cv::Vec3d& normal1 = tris[side1.triangle].n;
                const cv::Vec3d& normal2 = tris[side2.triangle].n;

                if (!isSharp(normal1, normal2))       // nearly flat: not a visible edge
                    continue;

                const Segment edge{ keyToPoint(side1.from), keyToPoint(side1.to), normal1, normal2 };

                if (cv::norm(edge.b - edge.a) >= kMinEdgeLen)   // shorter ones are tessellation noise
                    edges.push_back(edge);
            }
            return edges;
        }

        // Uniform random number in (0, 1) straight from the generator, so that every compiler gives the
        // same samples (std::uniform_real_distribution may differ between standard libraries).
        double uniform01(std::mt19937& gen) { return (gen() + 0.5) / 4294967296.0; }

        // ---------------------------------------------------------------- pieces of buildCubeSatModel

        // Smallest axis-aligned box around all triangle corners (STL coordinates)
        struct BoundingBox {
            cv::Vec3d lo, hi;                        // smallest and largest x, y, z
            cv::Vec3d centre() const { return 0.5 * (lo + hi); }
            cv::Vec3d size() const { return hi - lo; }
        };

        BoundingBox boundingBox(const std::vector<Triangle>& tris) {
            BoundingBox box{ tris[0].v[0], tris[0].v[0] };
            for (const Triangle& tri : tris)
                for (const cv::Vec3d& corner : tri.v)
                    for (int axis = 0; axis < 3; ++axis) {
                        box.lo[axis] = std::min(box.lo[axis], corner[axis]);
                        box.hi[axis] = std::max(box.hi[axis], corner[axis]);
                    }
            return box;
        }

        // The 6 outer plates (+X, -X, +Y, -Y, +Z, -Z), with their offsets measured from the box centre
        std::vector<SatFace> outerFaces(const std::vector<Triangle>& tris, const BoundingBox& box) {
            double planes[3][2];                     // [axis][0 = + side, 1 = - side], STL coordinates
            facePlanes(tris, box.lo, box.hi, planes);

            const cv::Vec3d centre = box.centre();
            std::vector<SatFace> faces;
            for (int axis = 0; axis < 3; ++axis)
                for (int sign : { +1, -1 }) {
                    const int side = sign > 0 ? 0 : 1;
                    SatFace face;
                    face.axis = axis;
                    face.sign = sign;
                    face.name = kFaceNames[faceIndex(axis, sign)];
                    face.normal = cv::Vec3d(0, 0, 0);
                    face.normal[axis] = sign;                                     // points out of the box
                    face.offset = sign * (planes[axis][side] - centre[axis]);     // distance from the centre
                    faces.push_back(face);
                }
            return faces;
        }

        // A feature edge lies inside one face (pocket, holes, chips): at most ONE of its coordinates is
        // near the outside of the box. An edge of the box outline is near the outside in two coordinates;
        // it looks the same for many orientations, so it is not used to tell the orientations apart.
        bool isFeatureEdge(const cv::Vec3d& p, const cv::Vec3d& half) {
            const int maxCoordsNearOutside = 1;
            int coordsNearOutside = 0;
            for (int axis = 0; axis < 3; ++axis)
                if (std::abs(p[axis]) > half[axis] - kFeatureMargin)
                    ++coordsNearOutside;
            return coordsNearOutside <= maxCoordsNearOutside;
        }

        // Cuts every sharp edge into pieces of about kEdgeStep mm and stores the middle of each piece
        void addEdgeSamples(CubeSatModel& model, const std::vector<Segment>& segments, const cv::Vec3d& centre) {
            for (const Segment& seg : segments) {
                const cv::Vec3d d = seg.b - seg.a;
                const double length = cv::norm(d);
                const int nPieces = std::max(1, static_cast<int>(length / kEdgeStep));

                for (int i = 0; i < nPieces; ++i) {
                    const double middleOfPiece = (i + 0.5) / nPieces;          // 0 = seg.a, 1 = seg.b
                    const cv::Vec3d p = seg.a + d * middleOfPiece - centre;    // model frame

                    model.edgePts.push_back(p);
                    model.edgeDir.push_back(d / length);
                    model.edgeNrm1.push_back(seg.n1);
                    model.edgeNrm2.push_back(seg.n2);
                    model.edgeLen.push_back(length / nPieces);                 // mm of edge this sample stands for
                    model.feature.push_back(isFeatureEdge(p, model.half) ? 1 : 0);
                }
            }
        }

        // Uniformly random point on a triangle. Two random numbers r1, r2 pick a point in the
        // parallelogram spanned by two sides; if it lands in the wrong half (r1 + r2 > 1), it is mirrored
        // back into the triangle.
        cv::Vec3d randomPointOnTriangle(const Triangle& tri, std::mt19937& gen) {
            double r1 = uniform01(gen);
            double r2 = uniform01(gen);
            if (r1 + r2 > 1.0) {
                r1 = 1.0 - r1;
                r2 = 1.0 - r2;
            }
            return tri.v[0] + r1 * (tri.v[1] - tri.v[0]) + r2 * (tri.v[2] - tri.v[0]);
        }

        // About one random point per kSurfArea mm^2 on every triangle (at least one per triangle),
        // with the normal of its triangle. Fixed seed: every run gives the same points.
        void addSurfaceSamples(CubeSatModel& model, const std::vector<Triangle>& tris, const cv::Vec3d& centre) {
            const unsigned kSeed = 0;
            std::mt19937 gen(kSeed);
            for (const Triangle& tri : tris) {
                const int nPoints = std::max(1, static_cast<int>(std::nearbyint(tri.area / kSurfArea)));
                for (int i = 0; i < nPoints; ++i) {
                    model.surface.push_back(randomPointOnTriangle(tri, gen) - centre);    // model frame
                    model.surfaceNrm.push_back(tri.n);
                }
            }
        }

        // ---------------------------------------------------------------- pieces of buildVoxels
        typedef std::array<int, 3> VoxelIndex;       // voxel number along x, y, z

        VoxelIndex voxelOf(const cv::Vec3d& p, const VoxelGrid& grid) {
            return { static_cast<int>(std::floor((p[0] - grid.lo[0]) / grid.size)),
                     static_cast<int>(std::floor((p[1] - grid.lo[1]) / grid.size)),
                     static_cast<int>(std::floor((p[2] - grid.lo[2]) / grid.size)) };
        }

        // One number per voxel, counted along z first, then y, then x
        int voxelKey(const VoxelIndex& v, const VoxelGrid& grid) {
            return (v[0] * grid.dims[1] + v[1]) * grid.dims[2] + v[2];
        }

    }  // namespace

    // Sorts the surface samples into cubes ("voxels") of `size` mm. To find the surface sample nearest to
    // a point, surfaceObservations() then only looks at the 27 voxels around that point instead of
    // checking all samples.
    //
    // Storage (a "bucket sort"): `order` lists the sample numbers voxel by voxel, and the samples of
    // voxel k are order[start[k]] ... order[start[k + 1] - 1].
    void buildVoxels(CubeSatModel& model, double size) {
        const std::vector<cv::Vec3d>& samples = model.surface;
        VoxelGrid& grid = model.vox;
        grid.size = size;
        grid.start.clear();
        grid.order.clear();
        if (samples.empty())
            return;

        // 1. Grid placement: one empty voxel of padding before the first sample on each axis, and one
        //    after the last, so the 3 x 3 x 3 neighbourhood of any sample stays inside the grid.
        const int kPaddingVoxels = 1;
        cv::Vec3d lowest = samples[0];
        for (const cv::Vec3d& s : samples)
            for (int axis = 0; axis < 3; ++axis)
                lowest[axis] = std::min(lowest[axis], s[axis]);
        grid.lo = lowest - cv::Vec3d(size, size, size) * kPaddingVoxels;

        // 2. The voxel of every sample, and the grid size that holds them all
        std::vector<VoxelIndex> voxelOfSample(samples.size());
        VoxelIndex highest = { 0, 0, 0 };
        for (size_t i = 0; i < samples.size(); ++i) {
            voxelOfSample[i] = voxelOf(samples[i], grid);
            for (int axis = 0; axis < 3; ++axis)
                highest[axis] = std::max(highest[axis], voxelOfSample[i][axis]);
        }
        for (int axis = 0; axis < 3; ++axis)
            grid.dims[axis] = highest[axis] + 1 + kPaddingVoxels;      // +1: indices start at 0

        // 3. Count the samples in every voxel (count of voxel k goes into start[k + 1])
        const size_t nVoxels = static_cast<size_t>(grid.dims[0]) * grid.dims[1] * grid.dims[2];
        std::vector<int> keyOfSample(samples.size());
        grid.start.assign(nVoxels + 1, 0);
        for (size_t i = 0; i < samples.size(); ++i) {
            keyOfSample[i] = voxelKey(voxelOfSample[i], grid);
            ++grid.start[keyOfSample[i] + 1];
        }

        // 4. Running total: start[k] = number of samples in all voxels before k = where voxel k begins
        for (size_t k = 0; k < nVoxels; ++k)
            grid.start[k + 1] += grid.start[k];

        // 5. Write every sample number into the next free place of its voxel
        std::vector<int> nextFree(grid.start.begin(), grid.start.end() - 1);
        grid.order.resize(samples.size());
        for (size_t i = 0; i < samples.size(); ++i)
            grid.order[nextFree[keyOfSample[i]]++] = static_cast<int>(i);
    }

    // Builds everything the pose estimation needs from the CAD file (see CubeSatModel.hpp).
    // All results are in the MODEL frame: STL axes, origin moved to the centre of the bounding box.
    bool buildCubeSatModel(const std::string& stlPath, CubeSatModel& model, std::string* error) {
        // 1. Triangles from the STL
        std::vector<Triangle> tris;
        if (!readStl(stlPath, tris, error))
            return false;
        if (tris.empty()) {
            if (error) *error = stlPath + " has no triangles";
            return false;
        }
        model = CubeSatModel();
        model.nTriangles = static_cast<int>(tris.size());

        // 2. Size of the body; its centre becomes the origin of the model frame
        const BoundingBox box = boundingBox(tris);
        const cv::Vec3d centre = box.centre();
        model.centreStl = centre;
        model.size = box.size();
        model.half = 0.5 * box.size();

        // 3. The 6 outer plates (where the stereo points land)
        model.faces = outerFaces(tris, box);

        // 4. Sharp CAD edges, cut into ~1 mm samples (matched against the image edges)
        const std::vector<Segment> segments = sharpEdges(tris);
        model.nSharpEdges = static_cast<int>(segments.size());
        addEdgeSamples(model, segments, centre);

        // 5. Random points on the whole surface (occlusion test, stereo point -> surface distance),
        //    sorted into voxels for a fast nearest-point search
        addSurfaceSamples(model, tris, centre);
        buildVoxels(model, kVoxel);

        // 6. Docking target, moved into the model frame
        model.dockPoint = kDockStl - centre;
        model.dockNormal = kDockNormal;
        model.dockSize[0] = kDockSize[0];
        model.dockSize[1] = kDockSize[1];
        return true;
    }

}  // namespace pe
