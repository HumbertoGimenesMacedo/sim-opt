#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

#include "simopt/linalg/gmres.hpp"
#include "simopt/linalg/sor.hpp"
#include "simopt/linalg/thomas.hpp"

using namespace simopt;
using Catch::Approx;

namespace {
// y = T_n(a,b,c) x
std::vector<double> tridiagApply(double a, double b, double c, const std::vector<double>& x) {
    const int n = static_cast<int>(x.size());
    std::vector<double> y(n);
    for (int i = 0; i < n; ++i) y[i] = b * x[i] + (i > 0 ? a * x[i - 1] : 0.0) + (i < n - 1 ? c * x[i + 1] : 0.0);
    return y;
}
}  // namespace

TEST_CASE("Thomas solves Toeplitz tridiagonal systems", "[linalg]") {
    const int n = 37;
    const double a = -1.3, b = 4.1, c = -0.7;
    std::vector<double> xTrue(n);
    for (int i = 0; i < n; ++i) xTrue[i] = std::sin(0.3 * i) + 0.1 * i;
    auto d = tridiagApply(a, b, c, xTrue);
    linalg::ToeplitzThomas T(n, a, b, c);
    auto x = d;
    T.solve(x.data());
    for (int i = 0; i < n; ++i) CHECK(x[i] == Approx(xTrue[i]).epsilon(1e-12).margin(1e-14));
}

TEST_CASE("Batched Thomas equals one-by-one solves bitwise", "[linalg]") {
    const int n = 20, count = 7, ld = 9;
    linalg::ToeplitzThomas T(n, -2.0, 5.5, -1.5);
    std::vector<double> X(static_cast<std::size_t>(n) * ld), Y, acc(X.size(), 1.0), acc2(X.size(), 1.0);
    for (std::size_t i = 0; i < X.size(); ++i) X[i] = std::cos(0.17 * i);
    Y = X;
    auto Z = X;
    T.solveBatched(X.data(), count, ld);
    T.solveBatchedAccumulate(Z.data(), count, ld, acc.data(), ld);
    for (int s = 0; s < count; ++s) T.solve(Y.data() + s, ld);
    for (int i = 0; i < n; ++i)
        for (int s = 0; s < count; ++s) {
            CHECK(X[i * ld + s] == Y[i * ld + s]);
            CHECK(Z[i * ld + s] == Y[i * ld + s]);
            CHECK(acc[i * ld + s] == 1.0 + Y[i * ld + s]);
        }
}

TEST_CASE("SOR in correction form converges to the Thomas solution", "[linalg]") {
    const int M = 50;
    const double a = 1.0, b = -2.3, c = 1.1;  // diagonally dominant
    std::vector<double> f(M + 2, 0.0), y(M + 2, 0.0), cbuf(M + 2, 0.0);
    for (int j = 1; j <= M; ++j) f[j] = std::sin(0.1 * j);
    y[0] = 0.4;
    y[M + 1] = -0.2;
    SolveControl ctl;
    ctl.tol = 1e-12;
    const auto rep = linalg::sorTridiagonal(a, b, c, 1.5, f.data(), y.data(), cbuf.data(), M, ctl);
    REQUIRE(rep.converged());
    CHECK(rep.residual < 1e-12);
    // reference: move boundary data to the right-hand side
    std::vector<double> d(M);
    for (int j = 1; j <= M; ++j) d[j - 1] = f[j] - (j == 1 ? a * y[0] : 0.0) - (j == M ? c * y[M + 1] : 0.0);
    linalg::ToeplitzThomas T(M, a, b, c);
    T.solve(d.data());
    for (int j = 1; j <= M; ++j) CHECK(y[j] == Approx(d[j - 1]).margin(1e-11));
}

TEST_CASE("SOR stops immediately when the guess already meets the tolerance", "[linalg]") {
    const int M = 10;
    std::vector<double> f(M + 2, 0.0), y(M + 2, 0.0), cbuf(M + 2, 0.0);
    SolveControl ctl;
    ctl.tol = 1e-8;
    const auto rep = linalg::sorTridiagonal(1.0, -3.0, 1.0, 1.2, f.data(), y.data(), cbuf.data(), M, ctl);
    CHECK(rep.converged());
    CHECK(rep.iters == 0);
}

TEST_CASE("Restarted GMRES solves a nonsymmetric system to the true-residual tolerance", "[linalg]") {
    const int n = 60;
    auto A = [n](const double* x, double* y) {
        for (int i = 0; i < n; ++i)
            y[i] = 3.0 * x[i] + (i > 0 ? -1.2 * x[i - 1] : 0.0) + (i < n - 1 ? -0.5 * x[i + 1] : 0.0);
    };
    auto P = [n](const double* v, double* z) {
        for (int i = 0; i < n; ++i) z[i] = v[i] / 3.0;
    };
    std::vector<double> b(n), x(n, 0.0), r(n);
    for (int i = 0; i < n; ++i) b[i] = 1.0 + 0.01 * i;
    linalg::GmresRestart rule;
    rule.m = 5;
    linalg::GmresWorkspace ws;
    SolveControl ctl;
    ctl.tol = 1e-10;
    const auto rep = linalg::gmres(A, P, b.data(), x.data(), n, rule, ctl, ws);
    REQUIRE(rep.converged());
    A(x.data(), r.data());
    double s = 0;
    for (int i = 0; i < n; ++i) s += (b[i] - r[i]) * (b[i] - r[i]);
    CHECK(std::sqrt(s) <= 1e-10);
    CHECK(std::sqrt(s) == Approx(rep.residual).epsilon(1e-6));
}

TEST_CASE("Interleaved four-column Thomas equals single solves bitwise", "[linalg]") {
    const int n = 23, ld = 26;
    linalg::ToeplitzThomas T(n, -1.0, 4.0, -1.0);
    std::vector<double> X(static_cast<std::size_t>(4) * ld);
    for (std::size_t i = 0; i < X.size(); ++i) X[i] = std::sin(0.31 * i) + 0.02 * i;
    auto Y = X;
    T.solve4(X.data(), ld);
    for (int q = 0; q < 4; ++q) T.solve(Y.data() + q * ld);
    CHECK(X == Y);
}

TEST_CASE("GMRES Arnoldi basis (CGS2) is orthonormal to working precision", "[linalg]") {
    const int n = 80, m = 40;
    auto A = [n](const double* x, double* y) {  // nonnormal, ill-conditioned bidiagonal-plus
        for (int i = 0; i < n; ++i)
            y[i] = (1.0 + 0.05 * i) * x[i] + (i > 0 ? -2.5 * x[i - 1] : 0.0) + (i < n - 1 ? 0.1 * x[i + 1] : 0.0);
    };
    auto P = [n](const double* v, double* z) { std::copy(v, v + n, z); };
    std::vector<double> b(n, 1.0);
    for (auto reorth : {linalg::GmresRestart::Reorth::Always, linalg::GmresRestart::Reorth::Selective}) {
        std::vector<double> x(n, 0.0);
        linalg::GmresRestart rule;
        rule.m = m;
        rule.maxRestarts = 1;  // one full cycle: V holds m+1 Arnoldi vectors
        rule.reorth = reorth;
        linalg::GmresWorkspace ws;
        SolveControl ctl;
        ctl.tol = 1e-300;
        linalg::gmres(A, P, b.data(), x.data(), n, rule, ctl, ws);
        double worst = 0.0;
        for (int i = 0; i <= m; ++i)
            for (int j = 0; j <= i; ++j) {
                double s = 0.0;
                for (int t = 0; t < n; ++t) s += ws.V[i * n + t] * ws.V[j * n + t];
                worst = std::max(worst, std::abs(s - (i == j ? 1.0 : 0.0)));
            }
        CHECK(worst < 1e-13);
    }
}
