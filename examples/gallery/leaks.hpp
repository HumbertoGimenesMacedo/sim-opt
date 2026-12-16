// Finding two leaks in a three-dimensional wind field: recover the rate and the position of two
// sources of a gas carried by a steady, swirling wind, from concentration sensors on masts.
//
//     -eps Laplace(u) + w . grad(u) = sum_m Q_m G(x - p_m)   in (0, L) x (0,1) x (0,1),   div w = 0,
//     u = 0 on the inlet x = 0 (clean air), free outflow at x = L, no flux through ground, lid and sides,
//     G: Gaussian of unit mass and width s,   F(z) = sum_s ((u_s - d_s) / d_max)^2,
//     z = (log Q_1, p_1 / l, log Q_2, p_2 / l):  8 unknowns, positions in units of l (one per axis).
//
// This is the case the inexact methods are made for: a large 3-D operator that nothing here
// assembles or factorizes. Finite volumes with first-order upwind fluxes on L N x N x N cells; the
// product A v is computed from the wind at the faces. Three facts about A do all the work:
//
//  1. The discrete wind is the curl of a vector potential, so it is divergence-free cell by cell.
//     Then A^T is the same stencil with the wind reversed: the adjoint is a gas blown upwind from
//     the sensors. GMRES, preconditioned by one Gauss-Seidel sweep along the flow, solves both.
//  2. A is an M-matrix: A^-1 >= 0. If A v >= 1 and A^T w >= 1 then ||A^-1||_inf <= max v and
//     ||A^-1||_1 <= max w, hence ||A^-1||_2 <= sqrt(max v max w): a rigorous bound from two
//     iterative solves, no factorization. The same with the sensors only (C: the sensor rows)
//     bounds ||C A^-1||_2, so the certified constants hold:
//         D_psi = ||A^-1 b'(z)|| <= ||A^-1|| ||b'(z)||,
//         D_R   = ||A^-T P A^-1 b'(z)|| <= (2 / d_max^2) ||C A^-1||^2 ||b'(z)||.
//  3. A does not depend on z (R = A u - b(z)), so the gradient error is linear in the residuals,
//     and ||b'(z)||_2 comes from an 8 x 8 Gram matrix whose entries are products of 1-D sums.
#pragma once

#include <array>

#include "common.hpp"
#include "simopt/linalg/gmres.hpp"

namespace simopt::gallery {

/// Upwind finite volumes of -eps Laplace(u) + w . grad(u) on nx x n x n cubic cells of side 1/n,
/// without a matrix. Cells are numbered k = (ix n + iy) n + iz. Rows are flux balances of a cell
/// (the equation integrated over the cell), so residuals have the units of a leak rate.
class Wind3 {
public:
    Wind3() = default;
    Wind3(int nx, int n, double eps, double shear, double swirl, double meander)
        : nx_(nx), n_(n), h_(1.0 / n), D_(eps / n), zero_(static_cast<std::size_t>(n), 0.0) {
        const double L = nx_ * h_, pi = std::numbers::pi;
        // vector potential on the edges; each flux is the circulation around its face, so the
        // fluxes of every cell add up to zero exactly (up to rounding)
        auto psiX = [&](double x, double y, double z) {
            return swirl * std::sin(pi * y) * std::sin(pi * z) * std::cos(2.0 * pi * x / L) / pi;
        };
        auto psiY = [&](double z) {
            return -((1.0 - 0.5 * shear) * z + 0.5 * shear * z * z);
        };  // w_x = 1 + shear (z - 1/2)
        auto psiZ = [&](double x, double y) { return meander * std::sin(pi * y) * std::sin(2.0 * pi * x / L) / pi; };
        const double h = h_;
        const std::size_t c = cells();
        fx_.resize(c + static_cast<std::size_t>(n_) * n_);
        fy_.assign(c, 0.0);
        fz_.assign(c, 0.0);
        for (int i = 0; i <= nx_; ++i)
            for (int j = 0; j < n_; ++j)
                for (int k = 0; k < n_; ++k)  // w_x = d(psi_z)/dy - d(psi_y)/dz on the face x = i h
                    fx_[at(i, j, k)] =
                        h * (psiZ(i * h, (j + 1) * h) - psiZ(i * h, j * h)) - h * (psiY((k + 1) * h) - psiY(k * h));
        for (int i = 0; i < nx_; ++i)
            for (int j = 0; j < n_; ++j)
                for (int k = 0; k < n_; ++k) {
                    const double xm = (i + 0.5) * h;
                    if (j > 0)  // lower y face: w_y = d(psi_x)/dz - d(psi_z)/dx
                        fy_[at(i, j, k)] = h * (psiX(xm, j * h, (k + 1) * h) - psiX(xm, j * h, k * h)) -
                            h * (psiZ((i + 1) * h, j * h) - psiZ(i * h, j * h));
                    if (k > 0)  // lower z face: w_z = d(psi_y)/dx - d(psi_x)/dy
                        fz_[at(i, j, k)] = -h * (psiX(xm, (j + 1) * h, k * h) - psiX(xm, j * h, k * h));
                }
        // diagonal: what leaves the cell; the same for A and A^T because the wind is divergence-free
        diag_.resize(c);
        for (int i = 0; i < nx_; ++i)
            for (int j = 0; j < n_; ++j)
                for (int k = 0; k < n_; ++k) {
                    const double w = fx_[at(i, j, k)], e = fx_[at(i + 1, j, k)], s = fy_[at(i, j, k)],
                                 b = fz_[at(i, j, k)];
                    require(w > 0.0 || (i > 0 && i < nx_), "leaks: the wind must enter through the inlet");
                    double d = std::max(-w, 0.0) + std::max(e, 0.0) + std::max(-s, 0.0) + std::max(-b, 0.0);
                    d += i > 0 ? D_ : 2.0 * D_;  // inlet: u = 0 at half a cell
                    if (i + 1 < nx_) d += D_;
                    if (j > 0) d += D_;
                    if (k > 0) d += D_;
                    if (j + 1 < n_) d += D_ + std::max(fy_[at(i, j + 1, k)], 0.0);
                    if (k + 1 < n_) d += D_ + std::max(fz_[at(i, j, k + 1)], 0.0);
                    diag_[at(i, j, k)] = d;
                }
    }

    int nx() const { return nx_; }
    int n() const { return n_; }
    double h() const { return h_; }
    std::size_t cells() const { return static_cast<std::size_t>(nx_) * n_ * n_; }
    std::size_t at(int i, int j, int k) const {
        return (static_cast<std::size_t>(i) * n_ + j) * n_ + static_cast<std::size_t>(k);
    }
    /// Wind (velocity) at the centre of a cell, for pictures.
    std::array<double, 3> velocity(int i, int j, int k) const {
        const double a = 0.5 / (h_ * h_);
        const double yp = j + 1 < n_ ? fy_[at(i, j + 1, k)] : 0.0, zp = k + 1 < n_ ? fz_[at(i, j, k + 1)] : 0.0;
        return {a * (fx_[at(i, j, k)] + fx_[at(i + 1, j, k)]), a * (fy_[at(i, j, k)] + yp),
                a * (fz_[at(i, j, k)] + zp)};
    }

    /// y = A v, or A^T v when `Adjoint` (the wind reversed).
    template <bool Adjoint>
    void apply(const double* v, double* y) const {
        for (int i = 0; i < nx_; ++i)
            for (int j = 0; j < n_; ++j) {
                const Line l = line(i, j, v);
                const std::size_t k0 = at(i, j, 0);
                const double* __restrict x = v + k0;
                double* __restrict o = y + k0;
                const double* __restrict d = diag_.data() + k0;
                for (int k = 0; k < n_; ++k) o[k] = d[k] * x[k] - inflow<Adjoint>(l, k);
                const double* __restrict fz = fz_.data() + k0;
                for (int k = 1; k < n_; ++k) o[k] -= (D_ + up<Adjoint>(fz[k])) * x[k - 1];
                for (int k = 0; k + 1 < n_; ++k) o[k] -= (D_ + up<!Adjoint>(fz[k + 1])) * x[k + 1];
            }
    }

    /// The preconditioner: one sweep from zero along the flow, plane by plane (inlet to outlet for A,
    /// outlet to inlet for A^T); in each plane, where the swirl turns every way, a symmetric
    /// Gauss-Seidel sweep.
    template <bool Adjoint>
    void sweep(const double* r, double* z, double* b) const {
        const std::size_t plane = static_cast<std::size_t>(n_) * n_;
        for (int ii = 0; ii < nx_; ++ii) {
            const int i = Adjoint ? nx_ - 1 - ii : ii;
            const std::size_t p0 = at(i, 0, 0);
            // what the plane receives: r plus the flow from the plane behind it
            const double* __restrict rp = r + p0;
            if (ii > 0) {
                const double* __restrict f = fx_.data() + (Adjoint ? p0 + plane : p0);
                const double* __restrict behind = Adjoint ? z + p0 + plane : z + p0 - plane;
                for (std::size_t c = 0; c < plane; ++c) b[c] = rp[c] + (D_ + std::max(f[c], 0.0)) * behind[c];
            } else {
                std::copy(rp, rp + plane, b);
            }
            for (int j = 0; j < n_; ++j) {  // upwards from zero
                const std::size_t k0 = p0 + static_cast<std::size_t>(j) * n_;
                double* __restrict o = z + k0;
                const double* __restrict d = diag_.data() + k0;
                const double* __restrict fz = fz_.data() + k0;
                const double* __restrict bb = b + static_cast<std::size_t>(j) * n_;
                if (j > 0) {
                    const double* __restrict below = z + k0 - n_;
                    const double* __restrict fy = fy_.data() + k0;
                    for (int k = 0; k < n_; ++k) o[k] = bb[k] + (D_ + up<Adjoint>(fy[k])) * below[k];
                } else {
                    std::copy(bb, bb + n_, o);
                }
                o[0] /= d[0];
                for (int k = 1; k < n_; ++k) o[k] = (o[k] + (D_ + up<Adjoint>(fz[k])) * o[k - 1]) / d[k];
            }
            for (int j = n_ - 1; j >= 0; --j) {  // and back down
                const std::size_t k0 = p0 + static_cast<std::size_t>(j) * n_;
                double* __restrict o = z + k0;
                const double* __restrict d = diag_.data() + k0;
                const double* __restrict fz = fz_.data() + k0;
                double* __restrict bb = b + static_cast<std::size_t>(j) * n_;
                if (j > 0) {
                    const double* __restrict below = z + k0 - n_;
                    const double* __restrict fy = fy_.data() + k0;
                    for (int k = 0; k < n_; ++k) bb[k] += (D_ + up<Adjoint>(fy[k])) * below[k];
                }
                if (j + 1 < n_) {
                    const double* __restrict above = z + k0 + n_;
                    const double* __restrict fy = fy_.data() + k0 + n_;
                    for (int k = 0; k < n_; ++k) bb[k] += (D_ + up<!Adjoint>(fy[k])) * above[k];
                }
                for (int k = 1; k < n_; ++k) bb[k] += (D_ + up<Adjoint>(fz[k])) * o[k - 1];
                o[n_ - 1] = bb[n_ - 1] / d[n_ - 1];
                for (int k = n_ - 2; k >= 0; --k) o[k] = (bb[k] + (D_ + up<!Adjoint>(fz[k + 1])) * o[k + 1]) / d[k];
            }
        }
    }

private:
    /// What enters a cell from its lower neighbour through a face with flux f (upper: up<!Adjoint>).
    template <bool Adjoint>
    static double up(double f) {
        return std::max(Adjoint ? -f : f, 0.0);
    }
    struct Line {  // the four neighbouring lines of cells and the fluxes towards them
        const double* __restrict w, * __restrict e, * __restrict s, * __restrict n;
        const double* __restrict fw, * __restrict fe, * __restrict fs, * __restrict fn;
        double dw, de, ds, dn;
    };
    Line line(int i, int j, const double* v) const {
        const double* z = zero_.data();
        const std::size_t k = at(i, j, 0), p = static_cast<std::size_t>(n_) * n_;
        const bool w = i > 0, e = i + 1 < nx_, s = j > 0, n = j + 1 < n_;
        return {w ? v + k - p : z,
                e ? v + k + p : z,
                s ? v + k - n_ : z,
                n ? v + k + n_ : z,
                fx_.data() + k,
                fx_.data() + k + p,
                fy_.data() + k,
                n ? fy_.data() + k + n_ : z,
                D_,
                D_,
                D_,
                D_};
    }
    template <bool Adjoint>
    static double inflow(const Line& l, int k) {
        return (l.dw + up<Adjoint>(l.fw[k])) * l.w[k] + (l.de + up<!Adjoint>(l.fe[k])) * l.e[k] +
            (l.ds + up<Adjoint>(l.fs[k])) * l.s[k] + (l.dn + up<!Adjoint>(l.fn[k])) * l.n[k];
    }

    int nx_ = 0, n_ = 0;
    double h_ = 0.0, D_ = 0.0;
    Vec fx_, fy_, fz_, diag_;  ///< flux through the lower faces of each cell (fx: one more plane)
    Vec zero_;                 ///< a line of zeros, for the neighbours outside the box
};

class Leaks {
public:
    struct Options {
        int N = 32;             ///< cells per unit length: the grid is length N x N x N
        int length = 2;         ///< length of the box along the wind
        double eps = 0.004;     ///< diffusivity (Peclet number 1 / eps)
        double shear = 0.6;     ///< mean wind 1 + shear (height - 1/2)
        double swirl = 0.45;    ///< strength of the vortex along the wind
        double meander = 0.12;  ///< sideways meander of the wind
        double width = 0.07;    ///< Gaussian width of a leak
        double unitX = 0.3;     ///< unit of the position along the wind, which the data see least
        double unit = 0.1;      ///< unit of the position across the wind and of the height
        int mastsX = 8;         ///< mastsX x mastsY masts with 3 sensors each
        int mastsY = 5;
        Vec zTrue = {0.2, 1.5, 3.0, 3.0, 0.0, 3.0, 7.0, 6.0};
        int restart = 3;
        int coarsening = 1;     ///< the state is written averaged over coarsening^3 cells
    };
    static constexpr int kPerLeak = 4;
    struct State {
        State(std::size_t n, std::size_t plane) : u(n, 0.0), psi(n, 0.0), b(n, 0.0), work(plane, 0.0) {}
        Vec u, psi, b, work;
        linalg::GmresWorkspace ws;
    };

    explicit Leaks(Options o) : opt_(std::move(o)) {
        require(opt_.N >= 8 && opt_.length >= 1, "leaks: need N >= 8 and length >= 1");
        require(!opt_.zTrue.empty() && opt_.zTrue.size() % kPerLeak == 0, "leaks: z_true holds 4 entries per leak");
        require(opt_.coarsening >= 1 && opt_.N % opt_.coarsening == 0, "leaks: coarsening must divide N");
        A_ = Wind3(opt_.length * opt_.N, opt_.N, opt_.eps, opt_.shear, opt_.swirl, opt_.meander);
        const auto cell = [&](double p) {
            return std::clamp(static_cast<int>(p * opt_.N), 0, opt_.N * opt_.length - 1);
        };
        for (int a = 0; a < opt_.mastsX; ++a)
            for (int b = 0; b < opt_.mastsY; ++b)
                for (double height : {0.2, 0.5, 0.8})
                    misfit_.sensors.push_back(static_cast<int>(A_.at(cell((a + 0.8) * opt_.length / opt_.mastsX),
                                                                     cell((b + 0.5) / opt_.mastsY), cell(height))));
        State st = makeState();
        solveState(opt_.zTrue, {1e-13, 10'000'000}, st);
        misfit_.setData(st.u);
        boundInverse(st);
    }

    std::string name() const { return "leaks"; }
    std::size_t designDim() const { return opt_.zTrue.size(); }
    std::size_t stateDim() const { return A_.cells(); }
    State makeState() const { return State(A_.cells(), static_cast<std::size_t>(A_.n()) * A_.n()); }

    SolveReport solveState(const Vec& z, const SolveControl& ctl, State& s) const {
        std::fill(s.b.begin(), s.b.end(), 0.0);
        for (std::size_t m = 0; m < leaks(); ++m)
            forEachCell(z, m, [&](std::size_t k, double b, double, double, double) { s.b[k] += b; });
        return solve<false>(s.b, s.u, s, ctl);
    }
    SolveReport solveAdjoint(const Vec&, const SolveControl& ctl, State& s) const {
        misfit_.derivative(s.u, s.b);
        return solve<true>(s.b, s.psi, s, ctl);
    }
    double objective(const Vec&, const State& s) const { return misfit_.value(s.u); }
    /// grad F = b'(z)' psi
    void gradient(const Vec& z, const State& s, Vec& g) const {
        g.assign(designDim(), 0.0);
        const double c = opt_.unit / (opt_.width * opt_.width), cx = opt_.unitX / (opt_.width * opt_.width);
        for (std::size_t m = 0; m < leaks(); ++m) {
            double* gm = g.data() + kPerLeak * m;
            forEachCell(z, m, [&](std::size_t k, double b, double dx, double dy, double dz) {
                const double t = b * s.psi[k];
                gm[0] += t;
                gm[1] += cx * dx * t;
                gm[2] += c * dy * t;
                gm[3] += c * dz * t;
            });
        }
    }
    void resetWarmStart(State& s, Equation eq) const {
        Vec& v = eq == Equation::State ? s.u : s.psi;
        std::fill(v.begin(), v.end(), 0.0);
    }

    std::optional<ErrorConstants> errorConstants(const Vec& z) const {
        const double nb = std::sqrt(std::max(0.0, linalg::symmetricEigenvalues(gram(z)).back())) * (1.0 + 1e-10);
        ErrorConstants c;
        c.adjoint = normInverse_ * nb;
        c.state = 2.0 / (misfit_.scale * misfit_.scale) * normSensors2_ * nb;
        c.dependsOnZ = true;
        return c;
    }
    /// The bounds ||A^-1||_2 and ||C A^-1||_2 (C: the sensor rows).
    std::pair<double, double> inverseBounds() const { return {normInverse_, std::sqrt(normSensors2_)}; }

    /// The concentration averaged over coarsening^3 cells, one column (see "field_shape").
    Field stateField(const State& s) const {
        const int c = opt_.coarsening, n = opt_.N / c, nx = n * opt_.length;
        Field f{"u", nx * n * n, 1, {}, Vec(static_cast<std::size_t>(nx) * n * n, 0.0)};
        for (int i = 0; i < nx; ++i) f.x.push_back((i + 0.5) / n);
        const double w = 1.0 / (static_cast<double>(c) * c * c);
        for (int i = 0; i < nx * c; ++i)
            for (int j = 0; j < n * c; ++j)
                for (int k = 0; k < n * c; ++k)
                    f.values[(static_cast<std::size_t>(i / c) * n + j / c) * n + k / c] += w * s.u[A_.at(i, j, k)];
        return f;
    }
    bool setData(const Vec& d) { return misfit_.replace(d); }
    void predictions(const State& s, Vec& out) const { misfit_.predict(s.u, out); }
    Measurements measurements() const {
        Measurements m;
        const int n = A_.n();
        for (std::size_t s = 0; s < misfit_.sensors.size(); ++s) {
            const int k = misfit_.sensors[s];
            m.index.push_back(k);
            m.x.push_back((k / (n * n) + 0.5) * A_.h());
            m.y.push_back((k / n % n + 0.5) * A_.h());
            m.z.push_back((k % n + 0.5) * A_.h());
            m.target.push_back(misfit_.data[s]);
        }
        return m;
    }
    Describe describe() const {
        const int n = opt_.N / opt_.coarsening;
        return {{"type", "leaks"},
                {"title", "finding two leaks in a 3-D wind field"},
                {"N", std::to_string(opt_.N)},
                {"eps", std::format("{:g}", opt_.eps)},
                {"wind", std::format("[{:g},{:g},{:g}]", opt_.shear, opt_.swirl, opt_.meander)},
                {"width", std::format("{:g}", opt_.width)},
                {"unit", std::format("[{0:g},{1:g},{1:g}]", opt_.unitX, opt_.unit)},
                {"unknowns", std::to_string(A_.cells())},
                {"sensors", std::to_string(misfit_.sensors.size())},
                {"field_layout", "volume"},
                {"field_shape", std::format("[{},{},{}]", n * opt_.length, n, n)},
                {"z_true", fmtVec(opt_.zTrue)},
                {"z_names", R"(["\\log Q_1","x_1","y_1","h_1","\\log Q_2","x_2","y_2","h_2"])"},
                {"z_label", "log rate and position of each leak"}};
    }
    const Wind3& wind() const { return A_; }

private:
    std::size_t leaks() const { return opt_.zTrue.size() / kPerLeak; }

    /// 1-D Gaussian weights of a leak along one axis (cells where they exceed rounding).
    struct Axis {
        int lo = 0, hi = 0;  // [lo, hi)
        Vec w, d;            // weight and distance to the centre
    };
    Axis axis(double centre, int cells) const {
        Axis a;
        const double h = A_.h(), s = opt_.width, reach = 9.0 * s;
        a.lo = std::clamp(static_cast<int>(std::floor((centre - reach) / h)), 0, cells);
        a.hi = std::clamp(static_cast<int>(std::ceil((centre + reach) / h)), a.lo, cells);
        for (int i = a.lo; i < a.hi; ++i) {
            const double d = (i + 0.5) * h - centre;
            a.d.push_back(d);
            a.w.push_back(h / (s * std::sqrt(2.0 * std::numbers::pi)) * std::exp(-0.5 * d * d / (s * s)));
        }
        return a;
    }
    std::array<Axis, 3> axes(const Vec& z, std::size_t m) const {
        const double* p = z.data() + kPerLeak * m;
        return {axis(opt_.unitX * p[1], A_.nx()), axis(opt_.unit * p[2], A_.n()), axis(opt_.unit * p[3], A_.n())};
    }
    /// fn(cell, b, dx, dy, dz): the rate b released in each cell near leak m, and the distance to it
    template <class Fn>
    void forEachCell(const Vec& z, std::size_t m, Fn&& fn) const {
        const auto [X, Y, Z] = axes(z, m);
        const double Q = std::exp(z[kPerLeak * m]);
        for (int i = X.lo; i < X.hi; ++i)
            for (int j = Y.lo; j < Y.hi; ++j) {
                const double qxy = Q * X.w[i - X.lo] * Y.w[j - Y.lo];
                const std::size_t k0 = A_.at(i, j, 0);
                for (int k = Z.lo; k < Z.hi; ++k)
                    fn(k0 + k, qxy * Z.w[k - Z.lo], X.d[i - X.lo], Y.d[j - Y.lo], Z.d[k - Z.lo]);
            }
    }
    /// b'(z)' b'(z): every entry is a product of three 1-D sums (the Gaussians are separable)
    Mat gram(const Vec& z) const {
        std::vector<std::array<Axis, 3>> a;
        for (std::size_t m = 0; m < leaks(); ++m) a.push_back(axes(z, m));
        const double s2 = opt_.width * opt_.width, scale[3] = {opt_.unitX / s2, opt_.unit / s2, opt_.unit / s2};
        Mat G(designDim());
        for (std::size_t m = 0; m < leaks(); ++m)
            for (std::size_t l = 0; l < leaks(); ++l) {
                double S[3][2][2] = {};  // per axis: sums of w_m w_l with or without each distance
                for (int x = 0; x < 3; ++x) {
                    const Axis &p = a[m][x], &q = a[l][x];
                    for (int i = std::max(p.lo, q.lo); i < std::min(p.hi, q.hi); ++i) {
                        const double ww = p.w[i - p.lo] * q.w[i - q.lo], dp = scale[x] * p.d[i - p.lo],
                                     dq = scale[x] * q.d[i - q.lo];
                        S[x][0][0] += ww;
                        S[x][1][0] += ww * dp;
                        S[x][0][1] += ww * dq;
                        S[x][1][1] += ww * dp * dq;
                    }
                }
                const double QQ = std::exp(z[kPerLeak * m] + z[kPerLeak * l]);
                for (int r = 0; r < kPerLeak; ++r)
                    for (int t = 0; t < kPerLeak; ++t) {
                        double v = QQ;
                        for (int x = 0; x < 3; ++x) v *= S[x][r == x + 1][t == x + 1];
                        G(kPerLeak * m + r, kPerLeak * l + t) = v;
                    }
            }
        return G;
    }

    template <bool Adjoint>
    SolveReport solve(const Vec& b, Vec& x, State& s, const SolveControl& ctl) const {
        linalg::GmresRestart rule;
        rule.m = opt_.restart;
        rule.maxRestarts = 1000;  // rounding level: stop instead of cycling
        const double n = static_cast<double>(A_.cells());
        return linalg::gmres([this](const double* v, double* y) { A_.apply<Adjoint>(v, y); },
                             [this, &s](const double* r, double* z) { A_.sweep<Adjoint>(r, z, s.work.data()); },
                             b.data(), x.data(), static_cast<int>(A_.cells()), rule, ctl, s.ws, {25.0 * n, 35.0 * n});
    }

    /// max of v >= A^-1 c (or A^-T c), c >= 0: v solves A v = c + slack with every residual entry
    /// below the slack, so A v >= c, and A^-1 >= 0 gives the inequality whatever the solver did.
    template <bool Adjoint>
    Vec above(const Vec& c, State& s) const {
        double slack = 0.0;
        for (double v : c) slack = std::max(slack, v);
        slack *= 1e-3;
        Vec rhs = c;
        for (double& v : rhs) v += slack;
        Vec v(c.size(), 0.0), Av(c.size());
        solve<Adjoint>(rhs, v, s, {0.5 * slack, 10'000'000});
        A_.apply<Adjoint>(v.data(), Av.data());
        for (std::size_t k = 0; k < c.size(); ++k)
            require(Av[k] >= c[k], "leaks: the comparison function of the error constants failed");
        return v;
    }
    void boundInverse(State& s) {
        const Vec one(A_.cells(), 1.0);
        Vec sensors(A_.cells(), 0.0);
        for (int k : misfit_.sensors) sensors[k] = 1.0;
        const Vec v = above<false>(one, s), w = above<true>(one, s), ws = above<true>(sensors, s);
        double atSensors = 0.0;
        for (int k : misfit_.sensors) atSensors = std::max(atSensors, v[k]);
        const auto top = [](const Vec& x) { return *std::max_element(x.begin(), x.end()); };
        normInverse_ = std::sqrt(top(v) * top(w));
        normSensors2_ = atSensors * top(ws);
    }

    Options opt_;
    Wind3 A_;
    Misfit misfit_;
    double normInverse_ = 0.0, normSensors2_ = 0.0;
};

}  // namespace simopt::gallery
