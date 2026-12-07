// Checks the relaxation factors against brute force.
//
//  (a) ODE: SOR on the tridiagonal system of z0 y'' + z1 y' + z2 y, with omega from eq. (2.48),
//      vs the omega that minimizes the iterations to a 1e-10 relative residual (cold start,
//      safeguard off), for several z and M.
//  (b) Laplace adjoint: GMRES left-preconditioned by one block-SOR sweep, omega from the closed
//      form for line SOR on the 5-point Laplacian vs a sweep of omega (cold solves, tol 1e-8).
//
//   simopt_omega_check
#include <cmath>
#include <cstdio>
#include <vector>

#include "simopt/core/solve.hpp"
#include "simopt/linalg/sor.hpp"
#include "simopt/problems/laplace2d.hpp"
#include "simopt/problems/second_order_ode.hpp"

using namespace simopt;
using namespace simopt::problems;

namespace {

long sorIters(const Vec& z, int M, double omega) {
    const double h = 1.0 / (M + 1);
    const double a = z[0] / (h * h), b = z[1] / (2 * h);
    const double sub = a - b, diag = z[2] - 2 * a, sup = a + b;
    std::vector<double> f(M + 2, 0.0), y(M + 2, 0.0), c(M + 2, 0.0);
    double nf = 0.0;
    for (int j = 1; j <= M; ++j) {
        f[j] = 1.0 + std::sin(7.0 * j * h) + j * h;
        nf += f[j] * f[j];
    }
    SolveControl ctl;
    ctl.tol = 1e-10 * std::sqrt(nf);
    ctl.maxIters = 2'000'000;
    linalg::SorSafeguards sg;
    sg.window = 1 << 30;  // no omega reduction: measure omega itself
    const auto r = linalg::sorTridiagonal(sub, diag, sup, omega, f.data(), y.data(), c.data(), M, ctl, sg);
    return r.converged() ? r.iters : -1;
}

}  // namespace

int main() {
    std::printf("== ODE: SOR relaxation, eq. (2.48) vs brute force (iterations to 1e-10 relative)\n");
    std::printf("%-30s %5s %9s %8s %10s %8s %8s\n", "z", "M", "w(2.48)", "it", "w_best", "it_best", "excess");
    const Vec zs[] = {
        {1, -3, -4, 1, 1, 5, 0, 0}, {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2}, {1, 4, -1, 1, 0, -2, 0, 1}};
    const char* names[] = {"z_ref (Sec. 7.2.1)", "z0 of the runs", "Fig. 2.4"};
    for (int iz = 0; iz < 3; ++iz)
        for (int M : {32, 64, 128, 256}) {
            SecondOrderOde::Options o;
            o.M = M;
            const double wf = SecondOrderOde(o).relaxation(zs[iz]);
            const long itf = sorIters(zs[iz], M, wf);
            double wb = 1.0;
            long itb = -1;
            for (double w = 1.0; w < 1.9995; w += 0.0005) {
                const long it = sorIters(zs[iz], M, w);
                if (it > 0 && (itb < 0 || it < itb)) itb = it, wb = w;
            }
            std::printf("%-30s %5d %9.4f %8ld %10.4f %8ld %7.1f%%\n", names[iz], M, wf, itf, wb, itb,
                        100.0 * (double(itf) / itb - 1.0));
        }

    std::printf("\n== Laplace adjoint: block-SOR preconditioner weight (GMRES(6), cold, tol 1e-8)\n");
    for (int M : {32, 64, 128}) {
        const double h = 1.0 / (M + 1), cs = std::cos(M_PI * h);
        const double rho = cs / (2.0 - cs);
        const double young = 2.0 / (1.0 + std::sqrt(1.0 - rho * rho));
        const double fit = 2.08188 - 2.52909 / std::pow(double(M), 0.59664);
        std::printf("M=%d  closed form %.4f  legacy fit %.4f\n", M, young, fit);
        std::vector<double> ws;
        for (double w = 1.0; w < 1.995; w += 0.02) ws.push_back(w);
        ws.push_back(young);
        ws.push_back(fit);
        double bestW = 0, bestT = 1e300;
        long bestIt = 0;
        for (double w : ws) {
            Laplace2D::Options o;
            o.M = M;
            o.restart.m = 6;
            o.precondOmega = w;
            Laplace2D p(o);
            auto wk = p.makeState();
            SolveControl ctl;
            ctl.tol = 1e-8;
            const Vec z = {0.5, 1.0, 0.25};
            p.solveState(z, ctl, wk);
            long it = 0;
            int n = 0;
            const Stopwatch sw;
            do {
                p.resetWarmStart(wk, Equation::Adjoint);
                it = p.solveAdjoint(z, ctl, wk).iters;
                ++n;
            } while (sw.seconds() < 0.2 || n < 3);
            const double t = sw.seconds() / n;
            const char* tag = w == young ? "  <- closed form" : (w == fit ? "  <- legacy fit" : "");
            std::printf("  w=%.4f  it=%6ld  %8.3f ms%s\n", w, it, 1e3 * t, tag);
            if (t < bestT) bestT = t, bestW = w, bestIt = it;
        }
        std::printf("  fastest: w=%.4f (%ld it, %.3f ms)\n", bestW, bestIt, 1e3 * bestT);
    }
    return 0;
}
