/// @file
/// Parameter estimation for a second-order linear ODE (thesis, Sec. 2.2.3 and 7.2):
///
///     z0 y'' + z1 y' + z2 y = z3 + z4 x + z5 x^2,  x in (0,1),  y(0) = z6, y(1) = z7,
///     F(z) = sum_{i in I} (u_i(z) - u*_i)^2  [+ lambda (z0 - target)^2, see Options::lambda]
///
/// State and adjoint equations are solved by SOR with the relaxation factor of eq. (2.48).
#pragma once

#include <limits>
#include "simopt/linalg/sor.hpp"

#include "simopt/problems/problem.hpp"

namespace simopt::problems {

class SecondOrderOde {
public:
    enum class OmegaFormula {
        Thesis,  ///< eq. (2.48): rho_J = 2 sqrt(a c) cos(pi/(M+1)) / |b|
        Legacy   ///< original code: rho_J = |a + c| cos(pi/(M+1)) / |b| (kept for regression)
    };
    struct Options {
        int M = 64;                                  ///< interior grid points
        int nP = 12;                                 ///< number of measurements
        Vec zRef = {1, -3, -4, 1, 1, 5, 0, 0};       ///< generates u* (Sec. 7.2.1)
        /// Tikhonov term lambda (z0 - lambdaTarget)^2. The objective (2.18) of the thesis has no
        /// such term, but the code that produced Ch. 7 used lambda = 10: without it z0..z5 are
        /// only determined up to a common scale (the ODE is homogeneous in them).
        double lambda = 10.0;
        double lambdaTarget = 1.0;
        OmegaFormula omega = OmegaFormula::Thesis;
        InitialGuess stateGuess = InitialGuess::Previous;
        InitialGuess adjointGuess = InitialGuess::Previous;
        linalg::SorSafeguards sor{};
    };

    /// Everything a solve mutates (the problem itself is immutable and reentrant).
    struct State {
        explicit State(int P)
            : u(P, 0.0), y(P, 0.0), f(P, 0.0), d(P, 0.0), c(P, 0.0), lu(3 * static_cast<std::size_t>(P), 0.0) {}
        Vec u;        ///< state (with Dirichlet values)
        Vec y;        ///< interior adjoint psi_1..psi_M, y[0] = y[M+1] = 0
        Vec f;        ///< state right-hand side p(x_j)
        Vec d;        ///< adjoint right-hand side dF/du (interior)
        Vec c;        ///< SOR correction scratch
        Vec lu;       ///< scratch of the direct solve (solveExact)
        double psiLeft = 0.0, psiRight = 0.0;  ///< adjoint at the Dirichlet rows
        /// SOR relaxation of the last (z0, z1, z2): ARTEA solves the state and the adjoint, often
        /// several times, at the same z, and omega (eq. 2.48) needs a square root
        double omega = 1.0, oz0 = std::numeric_limits<double>::quiet_NaN(), oz1 = oz0, oz2 = oz0;
        bool hasState = false, hasAdjoint = false;
    };

    explicit SecondOrderOde(Options opt);

    std::string name() const { return "ode"; }
    std::size_t designDim() const { return 8; }
    std::size_t stateDim() const { return static_cast<std::size_t>(P_); }
    State makeState() const;

    SolveReport solveState(const Vec& z, const SolveControl& ctl, State& ws) const;
    SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, State& ws) const;
    void gradient(const Vec& z, const State& ws, Vec& grad) const;
    /// Constants of ||g~ - grad F(z)|| <= dR ||R|| + dPsi ||r|| + q ||R|| (2a ||R|| + ||r||) at z:
    /// exact state and adjoint by Thomas (O(M), only for the constants), the 8 x M maps of the
    /// linearized error, their spectral norms, and a = ||A(z)^-1||_2 for the quadratic term.
    std::optional<ErrorConstants> errorConstants(const Vec& z) const;
    /// State and adjoint by LU with partial pivoting of the tridiagonal A(z) and A(z)^T (exact
    /// reference gradients); false if A(z) is singular.
    bool solveExact(const Vec& z, State& ws) const;
    double objective(const Vec& z, const State& ws) const;
    void resetWarmStart(State& ws, Equation eq) const;

    Field stateField(const State& ws) const;
    Measurements measurements() const;
    /// Replaces u* (noisy data); false if the size differs from the number of measurements.
    bool setData(const Vec& target) {
        if (target.size() != uStar_.size()) return false;
        uStar_ = target;
        return true;
    }
    /// u(z) at the measured nodes, in the order of measurements()
    void predictions(const State& ws, Vec& out) const {
        out.resize(I_.size());
        for (std::size_t i = 0; i < I_.size(); ++i) out[i] = ws.u[static_cast<std::size_t>(I_[i])];
    }
    std::vector<std::pair<std::string, std::string>> describe() const;
    /// Constant step of the thesis runs (Sec. 7.1): inversely proportional to the measurements.
    double suggestedStep() const { return 1.15 / static_cast<double>(opt_.nP); }

    /// Closed-form solution of the BVP (thesis, App. A.1); requires z1^2 - 4 z0 z2 >= 0.
    static double analyticalSolution(const Vec& z, double x);
    const Options& options() const { return opt_; }
    /// Relaxation factor used for parameters z.
    double relaxation(const Vec& z) const;

private:
    /// relaxation(z), cached in the workspace for repeated solves at the same z
    double cachedRelaxation(const Vec& z, State& ws) const;
    struct Coeffs {
        double a, b, c;  // sub, diag, super of T_M(a, b, c), eq. (2.33)
    };
    Coeffs coeffs(const Vec& z) const;

    Options opt_;
    int M_, P_;
    double dx_, invDx2_, inv2Dx_, cosPi_;
    Vec x_, x2_;
    std::vector<int> I_;  ///< measured grid indices (sorted, unique)
    Vec uStar_;
};

}  // namespace simopt::problems
