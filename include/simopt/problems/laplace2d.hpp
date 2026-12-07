/// @file
/// Parameter estimation for the Laplace equation on the unit square (thesis, Sec. 2.2.4, 7.3):
///
///     Laplace(u) = 0 in (0,1)^2,  u = f(y; z) = z0 + z1 y + ... + zl y^l on x = 1,  u = 0 elsewhere,
///     F(z) = sum_{i in I} (u_i(z) - u*_i)^2,
///
/// with I chosen by Latin hypercube sampling of M+1 cells mapped to nu vertices each (2.2.4.3),
/// plus the two corners of the x = 1 edge (ns = nu (M+1) + 2 at most).
///
/// State: AF1 (Alg. 2) with the periodic parameters of eq. (2.106) and Thomas (Alg. 3).
/// Adjoint: restarted GMRES, left-preconditioned by a block-SOR sweep, matrix-free.
#pragma once

#include <cstdint>

#include "simopt/linalg/gmres.hpp"
#include "simopt/linalg/thomas.hpp"
#include "simopt/problems/problem.hpp"

namespace simopt::problems {

class Laplace2D {
public:
    enum class AlphaRange {
        Thesis,  ///< eq. (2.106) on [mu_1, mu_M] (Obs. 2.15)
        Legacy   ///< original code: [1, 4/h^2]
    };
    struct Options {
        int M = 64;
        int degree = 2;                       ///< polynomial degree l (design dimension l+1)
        Vec zRef = {0.0, 1.0, -1.0};          ///< generates u* (Sec. 7.3.1)
        int nu = 4;                           ///< vertices per LHS sample (1..4)
        std::uint64_t seed = 1;               ///< LHS seed (portable)
        int nAlpha = 5;                       ///< length of the periodic AF1 sequence (Sec. 7.3.1)
        AlphaRange alphaRange = AlphaRange::Thesis;
        long maxStateIters = 1'000'000;
        int stagnationWindow = 10;            ///< AF1 stops if no 1e-4 relative drop in this many sweeps
        InitialGuess stateGuess = InitialGuess::Previous;
        InitialGuess adjointGuess = InitialGuess::Previous;
        linalg::GmresRestart restart{};       ///< restart rule of the adjoint GMRES
        /// Block-SOR weight of the adjoint preconditioner:
        ///   LineSor   optimal SOR weight for line (column-block) SOR on the 5-point Laplacian,
        ///             rho = cos(pi h)/(2 - cos(pi h)), omega = 2/(1 + sqrt(1 - rho^2));
        ///   LegacyFit fit of the original code, 2.08188 - 2.52909/M^0.59664 (approximates the
        ///             former to 0.5 %; kept for the thesis preset).
        enum class PrecondOmega { LineSor, LegacyFit };
        PrecondOmega precondRule = PrecondOmega::LineSor;
        double precondOmega = -1.0;           ///< > 0 overrides the rule
    };

    /// Everything a solve mutates (the problem itself is immutable and reentrant).
    struct State {
        State(int M, int P)
            : U(static_cast<std::size_t>(P) * P, 0.0),
              F(static_cast<std::size_t>(P) * P, 0.0),
              psi(static_cast<std::size_t>(M) * P, 0.0),
              b(static_cast<std::size_t>(M) * P, 0.0),
              dEdge(P, 0.0),
              zeros(P, 0.0) {}
        Vec U;      ///< state, column-major P x P, column index = x index
        Vec F;      ///< AF1 intermediate field
        Vec psi;    ///< adjoint on the interior columns (all P rows of each)
        Vec b;      ///< adjoint right-hand side on the interior columns
        Vec dEdge;  ///< dF/du on the x = 1 column
        Vec zeros;  ///< neighbour of the first/last block
        linalg::GmresWorkspace gmres;
        bool hasState = false, hasAdjoint = false;
    };

    explicit Laplace2D(Options opt);

    std::string name() const { return "laplace"; }
    std::size_t designDim() const { return static_cast<std::size_t>(opt_.degree) + 1; }
    std::size_t stateDim() const { return static_cast<std::size_t>(P_) * P_; }
    State makeState() const;

    SolveReport solveState(const Vec& z, const SolveControl& ctl, State& ws) const;
    SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, State& ws) const;
    void gradient(const Vec& z, const State& ws, Vec& grad) const;
    double objective(const Vec& z, const State& ws) const;
    /// u is linear in the boundary coefficients z and F is a least-squares misfit: F is quadratic.
    bool constantHessian() const { return true; }
    /// Sharp constants of ||g~ - grad F|| <= dR ||R|| + dPsi ||r_psi||: the gradient error is
    /// linear in the residuals, e = H R - G r_psi, and dR = ||H||_2, dPsi = ||G||_2 (independent
    /// of z; computed once, exactly, by a sine-transform solver).
    std::optional<ErrorConstants> errorConstants(const Vec&) const { return errorConstants_; }
    /// State and adjoint by the exact Dirichlet solve (sine transform along x, Thomas along y;
    /// O(M^3)), for exact reference gradients.
    bool solveExact(const Vec& z, State& ws) const;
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
        for (std::size_t i = 0; i < I_.size(); ++i) out[i] = ws.U[static_cast<std::size_t>(I_[i])];
    }
    std::vector<std::pair<std::string, std::string>> describe() const;
    /// Constant step of the thesis runs (Sec. 7.1): inversely proportional to the measurements.
    double suggestedStep() const { return 3.5 / (static_cast<double>(I_.size()) - 2.0); }

    /// Series solution of (2.49) for boundary data f(y; z) (Fourier sine coefficients in closed form).
    static double analyticalSolution(const Vec& z, double x, double y);
    const Options& options() const { return opt_; }
    const Vec& alphas() const { return alpha_; }
    int measuredCount() const { return static_cast<int>(I_.size()); }
    double precondOmega() const { return omegaP_; }

private:
    void buildSamples();
    void buildErrorConstants();

    Options opt_;
    int M_, P_;
    double h_, invH2_;
    Vec alpha_;
    std::vector<linalg::ToeplitzThomas> adi_;  ///< one pre-factored line solver per alpha
    linalg::ToeplitzThomas precondLine_;       ///< T_M(1, -4, 1) for the block-SOR preconditioner
    double omegaP_;
    std::vector<int> I_;  ///< measured linear indices col*P + row (column = x index), sorted unique
    Vec uStar_;
    ErrorConstants errorConstants_;
    Vec sine_;  ///< orthonormal sine matrix of the exact Dirichlet solve
};

}  // namespace simopt::problems
