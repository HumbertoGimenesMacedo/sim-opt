// Micro-benchmark of the four solvers (cold start to a fixed tolerance), and of the GMRES
// variants of the Laplace adjoint. Reports seconds per solve, iterations per solve and
// nanoseconds per iteration and unknown, the figure of merit of a memory-bound kernel.
//
//   simopt_bench [repeat-seconds]
#include <cstdio>
#include <cstdlib>
#include <string>

#include "simopt/core/solve.hpp"
#include "simopt/problems/laplace2d.hpp"
#include "simopt/problems/second_order_ode.hpp"

using namespace simopt;
using namespace simopt::problems;

namespace {

struct Timing {
    double seconds = 0.0;
    double iters = 0.0;
    int solves = 0;
};

template <class Solve>
Timing timeIt(Solve&& solve, double budget) {
    Timing t;
    const Stopwatch sw;
    do {
        const SolveReport r = solve();
        t.iters += static_cast<double>(r.iters);
        ++t.solves;
    } while (sw.seconds() < budget || t.solves < 3);
    t.seconds = sw.seconds() / t.solves;
    t.iters /= t.solves;
    return t;
}

void print(const char* what, int M, double unknowns, const Timing& t) {
    std::printf("%-34s M=%4d  %10.3f ms/solve  %9.0f it/solve  %7.3f ns/(it*unknown)\n", what, M, 1e3 * t.seconds,
                t.iters, 1e9 * t.seconds / (t.iters * unknowns));
}

}  // namespace

int main(int argc, char** argv) {
    const double budget = argc > 1 ? std::atof(argv[1]) : 0.5;
    SolveControl ctl;
    ctl.tol = 1e-8;

    for (int M : {32, 64, 128, 256}) {
        SecondOrderOde::Options o;
        o.M = M;
        SecondOrderOde p(o);
        auto ws = p.makeState();
        const Vec z = o.zRef;
        print("ODE state   (SOR, cold)", M, M,
              timeIt(
                  [&] {
                      p.resetWarmStart(ws, Equation::State);
                      return p.solveState(z, ctl, ws);
                  },
                  budget));
        p.solveState(z, ctl, ws);
        print("ODE adjoint (SOR, cold)", M, M,
              timeIt(
                  [&] {
                      p.resetWarmStart(ws, Equation::Adjoint);
                      return p.solveAdjoint(z, ctl, ws);
                  },
                  budget));
    }
    for (int M : {32, 64, 128}) {
        Laplace2D::Options o;
        o.M = M;
        const Vec z = {0.5, 1.0, 0.25};
        {
            Laplace2D p(o);
            auto ws = p.makeState();
            print("Laplace state (AF1, cold)", M, double(M) * M,
                  timeIt(
                      [&] {
                          p.resetWarmStart(ws, Equation::State);
                          return p.solveState(z, ctl, ws);
                      },
                      budget));
        }
        for (int m : {2, 3, 4, 6, 8})
            for (auto ro : {linalg::GmresRestart::Reorth::Always, linalg::GmresRestart::Reorth::Selective}) {
                o.restart.kind = linalg::GmresRestart::Kind::Fixed;
                o.restart.m = m;
                o.restart.reorth = ro;
                Laplace2D p(o);
                auto ws = p.makeState();
                p.solveState(z, ctl, ws);
                const std::string name = "Laplace adjoint GMRES(" + std::to_string(m) + ") " +
                    (ro == linalg::GmresRestart::Reorth::Always ? "MGS2" : "DGKS");
                print(name.c_str(), M, double(M) * (M + 2),
                      timeIt(
                          [&] {
                              p.resetWarmStart(ws, Equation::Adjoint);
                              return p.solveAdjoint(z, ctl, ws);
                          },
                          budget));
            }
    }
    return 0;
}
