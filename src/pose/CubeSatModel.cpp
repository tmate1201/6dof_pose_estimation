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

namespace pe {

    namespace {

        // ---------------------------------------------------------------- settings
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
                float v[9];
                std::memcpy(v, data.data() + 84 + static_cast<size_t>(i) * 50 + 12, sizeof(v));   // skip the stored normal
                Triangle& t = tris[i];
                for (int k = 0; k < 3; ++k) t.v[k] = cv::Vec3d(v[3 * k], v[3 * k + 1], v[3 * k + 2]);
                const cv::Vec3d c = (t.v[1] - t.v[0]).cross(t.v[2] - t.v[0]);
                t.area = 0.5 * cv::norm(c);
                t.n = c / (2.0 * t.area + 1e-12);
            }
            return true;
        }

        // Offset of the outer plate of each of the 6 faces (STL coordinates). Among the triangles whose
        // normal points along the direction and that lie within kPlaneDepth of the outermost point,
        // the plane offset carrying the largest total area wins (1/10 mm bins).
        void facePlanes(const std::vector<Triangle>& tris, const cv::Vec3d& lo, const cv::Vec3d& hi, double planes[3][2]) {
            for (int ax = 0; ax < 3; ++ax)
                for (int si = 0; si < 2; ++si) {
                    const double s = si == 0 ? 1.0 : -1.0;
                    const double outer = s > 0 ? hi[ax] : lo[ax];
                    std::map<long long, double> areaAt;                    // offset in 1/10 mm -> area
                    for (const Triangle& t : tris) {
                        if (t.n[ax] * s <= 0.999) continue;
                        const double c = (t.v[0][ax] + t.v[1][ax] + t.v[2][ax]) / 3.0;
                        if (std::abs(c - outer) >= kPlaneDepth) continue;
                        areaAt[static_cast<long long>(std::nearbyint(c * 10.0))] += t.area;
                    }
                    double best = -1.0, offset = outer;
                    for (const auto& kv : areaAt)
                        if (kv.second > best) { best = kv.second; offset = kv.first / 10.0; }
                    planes[ax][si] = offset;
                }
        }

        struct Segment {
            cv::Vec3d a, b;      // end points
            cv::Vec3d n1, n2;    // normals of the two triangles
        };

        // Mesh edges whose two triangles meet at more than kEdgeAngleDeg.
        // Vertices are merged after rounding to 1/1000 mm; every edge of a watertight mesh then appears
        // in exactly two triangles, which are found by sorting the edges by their two vertex numbers.
        std::vector<Segment> sharpEdges(const std::vector<Triangle>& tris) {
            typedef std::array<long long, 3> Key;
            std::map<Key, int> ids;
            std::vector<Key> corner(tris.size() * 3);
            for (size_t i = 0; i < tris.size(); ++i)
                for (int k = 0; k < 3; ++k) {
                    Key key;
                    for (int c = 0; c < 3; ++c) key[c] = static_cast<long long>(std::nearbyint(tris[i].v[k][c] * 1000.0));
                    corner[3 * i + k] = key;
                    ids[key] = 0;
                }
            std::vector<cv::Vec3d> verts;
            verts.reserve(ids.size());
            for (auto& kv : ids) {                                         // numbered in sorted order
                kv.second = static_cast<int>(verts.size());
                verts.push_back(cv::Vec3d(kv.first[0] / 1000.0, kv.first[1] / 1000.0, kv.first[2] / 1000.0));
            }

            struct MeshEdge { int a, b, tri; };
            std::vector<MeshEdge> edges;
            edges.reserve(tris.size() * 3);
            for (int k = 0; k < 3; ++k)                                    // edge k joins corners k and k + 1
                for (size_t i = 0; i < tris.size(); ++i) {
                    const int p = ids[corner[3 * i + k]], q = ids[corner[3 * i + (k + 1) % 3]];
                    edges.push_back({ std::min(p, q), std::max(p, q), static_cast<int>(i) });
                }
            std::stable_sort(edges.begin(), edges.end(), [](const MeshEdge& x, const MeshEdge& y) {
                return x.a != y.a ? x.a < y.a : x.b < y.b;
            });

            const double cosLimit = std::cos(kEdgeAngleDeg * kPi / 180.0);
            std::vector<Segment> out;
            for (size_t i = 0; i + 1 < edges.size(); ++i) {
                if (edges[i].a != edges[i + 1].a || edges[i].b != edges[i + 1].b) continue;
                const cv::Vec3d& n1 = tris[edges[i].tri].n;
                const cv::Vec3d& n2 = tris[edges[i + 1].tri].n;
                if (n1.dot(n2) >= cosLimit) continue;                      // nearly flat: not a visible edge
                Segment s{ verts[edges[i].a], verts[edges[i].b], n1, n2 };
                if (cv::norm(s.b - s.a) >= kMinEdgeLen) out.push_back(s);
            }
            return out;
        }

        // Uniform random number in (0, 1) straight from the generator, so that every compiler gives the
        // same samples (std::uniform_real_distribution may differ between standard libraries).
        double uniform01(std::mt19937& gen) { return (gen() + 0.5) / 4294967296.0; }

    }  // namespace

    void buildVoxels(CubeSatModel& model, double size) {
        VoxelGrid& v = model.vox;
        v.size = size;
        v.start.clear();
        v.order.clear();
        const std::vector<cv::Vec3d>& S = model.surface;
        if (S.empty()) return;

        cv::Vec3d lo = S[0];
        for (const cv::Vec3d& s : S)
            for (int c = 0; c < 3; ++c) lo[c] = std::min(lo[c], s[c]);
        for (int c = 0; c < 3; ++c) v.lo[c] = lo[c] - size;

        std::vector<std::array<int, 3>> ijk(S.size());
        int top[3] = { 0, 0, 0 };
        for (size_t i = 0; i < S.size(); ++i)
            for (int c = 0; c < 3; ++c) {
                ijk[i][c] = static_cast<int>(std::floor((S[i][c] - v.lo[c]) / size));
                top[c] = std::max(top[c], ijk[i][c]);
            }
        for (int c = 0; c < 3; ++c) v.dims[c] = top[c] + 2;

        // counting sort by voxel key = (i * dimY + j) * dimZ + k
        const size_t nVox = static_cast<size_t>(v.dims[0]) * v.dims[1] * v.dims[2];
        std::vector<int> key(S.size());
        v.start.assign(nVox + 1, 0);
        for (size_t i = 0; i < S.size(); ++i) {
            key[i] = (ijk[i][0] * v.dims[1] + ijk[i][1]) * v.dims[2] + ijk[i][2];
            ++v.start[key[i] + 1];
        }
        for (size_t k = 0; k < nVox; ++k) v.start[k + 1] += v.start[k];
        std::vector<int> next(v.start.begin(), v.start.end() - 1);
        v.order.resize(S.size());
        for (size_t i = 0; i < S.size(); ++i) v.order[next[key[i]]++] = static_cast<int>(i);
    }

    bool buildCubeSatModel(const std::string& stlPath, CubeSatModel& model, std::string* error) {
        std::vector<Triangle> tris;
        if (!readStl(stlPath, tris, error)) return false;
        if (tris.empty()) {
            if (error) *error = stlPath + " has no triangles";
            return false;
        }
        model = CubeSatModel();
        model.nTriangles = static_cast<int>(tris.size());

        // bounding box -> centre and size
        cv::Vec3d lo = tris[0].v[0], hi = tris[0].v[0];
        for (const Triangle& t : tris)
            for (int k = 0; k < 3; ++k)
                for (int c = 0; c < 3; ++c) {
                    lo[c] = std::min(lo[c], t.v[k][c]);
                    hi[c] = std::max(hi[c], t.v[k][c]);
                }
        const cv::Vec3d centre = 0.5 * (lo + hi);
        model.centreStl = centre;
        model.size = hi - lo;
        model.half = 0.5 * (hi - lo);

        // the 6 plates
        double planes[3][2];
        facePlanes(tris, lo, hi, planes);
        for (int ax = 0; ax < 3; ++ax)
            for (int si = 0; si < 2; ++si) {
                SatFace f;
                f.axis = ax;
                f.sign = si == 0 ? 1 : -1;
                f.name = kFaceNames[2 * ax + si];
                f.normal = cv::Vec3d(0, 0, 0);
                f.normal[ax] = f.sign;
                f.offset = f.sign * (planes[ax][si] - centre[ax]);
                model.faces.push_back(f);
            }

        // sharp edges, sampled every kEdgeStep mm
        const std::vector<Segment> seg = sharpEdges(tris);
        model.nSharpEdges = static_cast<int>(seg.size());
        for (const Segment& s : seg) {
            const cv::Vec3d d = s.b - s.a;
            const double L = cv::norm(d);
            const int k = std::max(1, static_cast<int>(L / kEdgeStep));
            for (int i = 0; i < k; ++i) {
                const cv::Vec3d p = s.a + d * ((i + 0.5) / k) - centre;
                model.edgePts.push_back(p);
                model.edgeDir.push_back(d / L);
                model.edgeNrm1.push_back(s.n1);
                model.edgeNrm2.push_back(s.n2);
                model.edgeLen.push_back(L / k);
                // feature edge = inside a face: at most one coordinate is close to the outside.
                // The box outline (two coordinates close to the outside) fits every orientation equally.
                int nearOutside = 0;
                for (int c = 0; c < 3; ++c)
                    if (std::abs(p[c]) > model.half[c] - kFeatureMargin) ++nearOutside;
                model.feature.push_back(nearOutside <= 1 ? 1 : 0);
            }
        }

        // surface samples: uniform random points on every triangle, about 1 per kSurfArea mm^2
        std::mt19937 gen(0);
        for (const Triangle& t : tris) {
            const int k = std::max(1, static_cast<int>(std::nearbyint(t.area / kSurfArea)));
            for (int i = 0; i < k; ++i) {
                double r1 = uniform01(gen), r2 = uniform01(gen);
                if (r1 + r2 > 1.0) { r1 = 1.0 - r1; r2 = 1.0 - r2; }      // fold back into the triangle
                model.surface.push_back(t.v[0] + r1 * (t.v[1] - t.v[0]) + r2 * (t.v[2] - t.v[0]) - centre);
                model.surfaceNrm.push_back(t.n);
            }
        }
        buildVoxels(model, kVoxel);

        model.dockPoint = kDockStl - centre;
        model.dockNormal = kDockNormal;
        model.dockSize[0] = kDockSize[0];
        model.dockSize[1] = kDockSize[1];
        return true;
    }

}  // namespace pe
