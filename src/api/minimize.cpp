// simopt::Minimizer: Options -> the object graph of one run. The theory glue (H.8 constants,
// zeta of H.12, the H.13 factor, theta and the Lipschitz estimate) lives here, once, for the
// library and the command-line program alike.
#include "simopt/minimize.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>

#include "simopt/oracle/curvature.hpp"
#include "simopt/tools.hpp"

namespace simopt {

namespace {

class CallbackSink final : public instrument::EventSink {
public:
    CallbackSink(IterationCallback cb, int every) : cb_(std::move(cb)), every_(std::max(1, every)) {}
    bool wantsIteration(int k) const override { return k % every_ == 0; }
    void onIteration(const IterationEvent& e) override {
        if (!cb_(e)) stop_ = true;
    }
    bool stopRequested() const override { return stop_; }

private:
    IterationCallback cb_;
    int every_;
    bool stop_ = false;
};

optim::H8Params h8Of(const DirectionOptions& d) {
    if (d.h8) return *d.h8;
    optim::H8Params p;
    p.c1p = d.kind == DirectionOptions::Kind::SteepestDescent ? 1.0 : 0.8;  // -g~ meets (5.10a) with c1' = 1
    p.c2p = 1.0;
    return p;
}

GammaOptions::Kind gammaKindOf(const GammaOptions& g, const problems::Problem& p) {
    if (g.kind != GammaOptions::Kind::Auto) return g.kind;
    return p.providesErrorConstants() ? GammaOptions::Kind::Certified : GammaOptions::Kind::Calibrated;
}

/// zeta of H.12 that the oracle guarantees, if the options determine it: 0 for fixed tolerances
/// (essentially exact gradients), safety * c1'/c2' for the certified and calibrated controllers
/// (the same zeta they aim at); unknown for fixed, scheduled and custom gammas.
std::optional<double> oracleZeta(const Options& o, const problems::Problem& p, const optim::H8Params& h8) {
    if (o.oracle.kind != OracleOptions::Kind::Artea) return 0.0;
    switch (gammaKindOf(o.oracle.gamma, p)) {
        case GammaOptions::Kind::Certified:
            return o.oracle.gamma.certified.safety * h8.c1p / h8.c2p;
        case GammaOptions::Kind::Calibrated:
            return o.oracle.gamma.calibrated.safety * h8.c1p / h8.c2p;
        default:
            return std::nullopt;
    }
}

}  // namespace

Options Options::gd() {
    Options o;
    o.oracle.kind = OracleOptions::Kind::FixedTolerance;
    o.direction.kind = DirectionOptions::Kind::SteepestDescent;
    return o;
}

Options Options::igd() {
    Options o;
    o.direction.kind = DirectionOptions::Kind::SteepestDescent;
    return o;
}

Minimizer::~Minimizer() = default;

Minimizer::Minimizer(std::shared_ptr<const problems::Problem> problem, Options options)
    : problem_(std::move(problem)), opt_(std::move(options)) {
    require(problem_ != nullptr, "minimize: no problem");
    const problems::Problem& p = *problem_;
    const optim::H8Params h8 = h8Of(opt_.direction);

    // ---- oracle ----
    const OracleOptions& oo = opt_.oracle;
    if (oo.kind == OracleOptions::Kind::FixedTolerance) {
        oracle_ = std::make_unique<oracle::FixedToleranceOracle>(p, oo.tauR, oo.tauPsi, oo.artea.solverMaxIters);
    } else if (oo.kind == OracleOptions::Kind::Direct) {
        oracle_ = std::make_unique<oracle::DirectOracle>(p);
    } else {
        const GammaOptions& g = oo.gamma;
        std::unique_ptr<oracle::ToleranceController> ctl;
        switch (gammaKindOf(g, p)) {
            case GammaOptions::Kind::Certified:
                require(p.providesErrorConstants(),
                        "certified gamma: the problem must provide errorConstants() (use Calibrated otherwise)");
                ctl = std::make_unique<oracle::CertifiedGamma>(p, g.certified);
                break;
            case GammaOptions::Kind::Calibrated:
                ctl = std::make_unique<oracle::CalibratedGamma>(g.calibrated);
                break;
            case GammaOptions::Kind::Fixed:
                ctl = std::make_unique<oracle::FixedGamma>(g.gamma1, g.gamma2);
                break;
            case GammaOptions::Kind::Scheduled:
                require(static_cast<bool>(g.schedule), "scheduled gamma: GammaOptions::schedule is empty");
                ctl = std::make_unique<oracle::ScheduledGamma>(g.gamma1, g.gamma2, g.schedule, g.scheduleName);
                break;
            case GammaOptions::Kind::Custom:
                require(static_cast<bool>(g.custom), "custom gamma: GammaOptions::custom is empty");
                ctl = g.custom(p);
                require(ctl != nullptr, "custom gamma: the factory returned no controller");
                break;
            case GammaOptions::Kind::Auto:
                break;  // resolved by gammaKindOf
        }
        oracle_ = std::make_unique<oracle::ArteaOracle>(p, std::move(ctl), oo.artea);
    }

    // ---- direction, always under the H.8 safeguard ----
    std::unique_ptr<optim::DirectionRule> inner;
    switch (opt_.direction.kind) {
        case DirectionOptions::Kind::SteepestDescent:
            inner = std::make_unique<optim::SteepestDescent>();
            break;
        case DirectionOptions::Kind::Bfgs:
            inner = std::make_unique<optim::Bfgs>(p.designDim(), opt_.direction.bfgs);
            break;
        case DirectionOptions::Kind::Custom:
            require(static_cast<bool>(opt_.direction.custom), "custom direction: DirectionOptions::custom is empty");
            inner = opt_.direction.custom(p.designDim());
            require(inner != nullptr, "custom direction: the factory returned no rule");
            break;
    }
    auto dir = std::make_unique<optim::H8Safeguard>(std::move(inner), h8);

    // ---- step ----
    const StepOptions& so = opt_.step;
    optim::StepRule step;
    step.kind = so.kind == StepOptions::Kind::Constant ? optim::StepRule::Kind::Constant
        : so.kind == StepOptions::Kind::Diminishing    ? optim::StepRule::Kind::Diminishing
                                                       : optim::StepRule::Kind::Theory;
    step.b = so.b;
    if (so.kind == StepOptions::Kind::Theory) {
        double zeta;
        if (std::isfinite(so.zeta)) {
            zeta = so.zeta;
        } else {
            const auto z = oracleZeta(opt_, p, h8);
            require(z.has_value(),
                    "theory step with a fixed, scheduled or custom gamma: give StepOptions::zeta (the H.12 constant)");
            zeta = *z;
        }
        step.zeta = zeta;
        step.factor = optim::admissibleStepFactor(h8.c1p, h8.c2p, zeta);
        // theta < 1 leaves room for gamma > 0 in H.13 and for the error of the estimated L, which
        // is a lower bound of the Lipschitz constant on the level set unless F is quadratic. Auto
        // (E06): 0.99 with exact L (quadratic F, nothing to re-estimate), otherwise 0.9 and
        // scheduled re-estimates (at 0.99 GD diverges on the ODE: L grows ~3 % along the path).
        const bool exactL = p.constantHessian();
        step.theta = std::isnan(so.theta) ? (exactL ? 0.99 : 0.9) : so.theta;
        require(step.theta > 0 && step.theta < 1, "step: theta must be in (0, 1) (H.13 needs gamma > 0)");
        step.adapt = so.adapt.value_or(!exactL);
        step.firstReestimate = so.firstReestimate;
        if (so.lipschitz > 0) {
            step.lipschitz = so.lipschitz;
        } else if (so.lipschitzAt) {
            step.lipschitzAt = so.lipschitzAt;
        } else {
            const problems::Problem* prob = problem_.get();
            step.lipschitzAt = [prob](const Vec& z) { return oracle::estimateCurvature(*prob, z).lipschitz; };
        }
    } else if (std::isnan(so.t)) {
        const auto t = p.suggestedStep();
        require(t.has_value(), "step: t = auto needs a problem with suggestedStep(); give StepOptions::t");
        step.t = *t;
    } else {
        step.t = so.t;
    }
    optimizer_ = std::make_unique<optim::Igdmd>(*oracle_, std::move(dir), step, opt_.stop, &bus_);
}

const oracle::ToleranceController* Minimizer::controller() const {
    if (const auto* a = dynamic_cast<const oracle::ArteaOracle*>(oracle_.get())) return &a->controller();
    return nullptr;
}

void Minimizer::onIteration(IterationCallback cb, int every) {
    require(static_cast<bool>(cb), "onIteration: empty callback");
    owned_.push_back(std::make_unique<CallbackSink>(std::move(cb), every));
    bus_.subscribe(*owned_.back());
}

Result Minimizer::run(const Vec& z0) {
    require(!ran_, "Minimizer::run: a Minimizer runs once; build a new one for another run");
    require(z0.size() == problem_->designDim(), "minimize: z0 has the wrong dimension for this problem");
    ran_ = true;
    Result r;
    if (opt_.step.kind == StepOptions::Kind::Constant && opt_.step.checkAdmissible) {
        const StepBound b = admissibleStep(*problem_, z0, opt_);
        if (step().t > b.tMax)
            r.warnings.push_back(
                std::format("constant step t = {:g} exceeds the H.13 bound {:g} at z0 (L = {:g}, zeta = {:g}): "
                            "convergence is not guaranteed",
                            step().t, b.tMax, b.lipschitz, b.zeta));
    }
    r.summary = optimizer_->run(z0);
    r.oracle = oracle_->name();
    if (const auto* c = controller()) r.gamma = c->describe();
    r.direction = optimizer_->direction().describe();
    return r;
}

Result minimize(std::shared_ptr<const problems::Problem> problem, const Vec& z0, const Options& options,
                IterationCallback callback) {
    Minimizer m(std::move(problem), options);
    if (callback) m.onIteration(std::move(callback));
    return m.run(z0);
}

// ------------------------------------------------------------------------------------- tools

GradientCheck checkGradient(const problems::Problem& p, const Vec& z, double tol, double relStep) {
    GradientCheck c;
    c.adjoint = oracle::referenceGradient(p, z, tol).grad;
    auto ws = p.makeWorkspace();
    SolveControl ctl;
    ctl.tol = tol;
    auto F = [&](const Vec& zz) {
        if (p.providesExactSolve() && p.solveExact(zz, *ws)) return p.objective(zz, *ws);
        p.solveState(zz, ctl, *ws);
        return p.objective(zz, *ws);
    };
    c.finiteDifference.resize(z.size());
    for (std::size_t i = 0; i < z.size(); ++i) {
        const double h = relStep * std::max(1.0, std::abs(z[i]));
        Vec zp = z, zm = z;
        zp[i] += h;
        zm[i] -= h;
        c.finiteDifference[i] = (F(zp) - F(zm)) / (2 * h);
    }
    c.relativeError = norm2(c.adjoint - c.finiteDifference) / std::max(1e-300, norm2(c.finiteDifference));
    return c;
}

TaylorTest taylorTest(const problems::Problem& p, const Vec& z, const Vec& direction, double eps0, int levels,
                      double tol) {
    require(eps0 > 0 && levels >= 3, "taylorTest: need eps0 > 0 and at least 3 levels");
    TaylorTest t;
    const std::size_t n = z.size();
    if (direction.empty()) {
        std::uint64_t x = 0x5DEECE66Dull;  // splitmix64: the same direction on every platform
        t.direction.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            x += 0x9E3779B97F4A7C15ull;
            std::uint64_t r = x;
            r = (r ^ (r >> 30)) * 0xBF58476D1CE4E5B9ull;
            r = (r ^ (r >> 27)) * 0x94D049BB133111EBull;
            r ^= r >> 31;
            const double u = static_cast<double>(r >> 11) * 0x1.0p-53;  // [0, 1)
            t.direction[i] = (2.0 * u - 1.0) * std::max(1.0, std::abs(z[i]));
        }
    } else {
        require(direction.size() == n, "taylorTest: direction has the wrong size");
        t.direction = direction;
    }
    const double nv = norm2(t.direction);
    require(nv > 0, "taylorTest: zero direction");
    for (double& v : t.direction) v /= nv;

    const auto ref = oracle::referenceGradient(p, z, tol);
    require(ref.ok, "taylorTest: the reference gradient at z failed");
    t.direct = ref.direct;
    t.slope = dot(ref.grad, t.direction);
    auto ws = p.makeWorkspace();
    SolveControl ctl;
    ctl.tol = tol;
    auto F = [&](const Vec& zz) {
        if (t.direct && p.solveExact(zz, *ws)) return p.objective(zz, *ws);
        p.solveState(zz, ctl, *ws);
        return p.objective(zz, *ws);
    };
    const double F0 = ref.objective;
    for (int k = 0; k < levels; ++k) {
        const double e = eps0 * std::ldexp(1.0, -k);
        Vec zz = z;
        for (std::size_t i = 0; i < n; ++i) zz[i] += e * t.direction[i];
        const double Fe = F(zz);
        t.eps.push_back(e);
        t.r1.push_back(std::abs(Fe - F0));
        t.r2.push_back(std::abs(Fe - F0 - e * t.slope));
    }
    // below ~1e3 ulps of F (direct) or the solver tolerance's effect, r2 is rounding noise
    const double floor = 1e3 * std::numeric_limits<double>::epsilon() * std::max(std::abs(F0), 1e-300);
    Vec valid;
    for (int k = 0; k + 1 < levels; ++k) {
        const bool ok1 = t.r1[k + 1] > floor, ok2 = t.r2[k + 1] > floor;
        t.order1.push_back(ok1 ? std::log2(t.r1[k] / t.r1[k + 1]) : oracle::kNaN);
        t.order2.push_back(ok2 ? std::log2(t.r2[k] / t.r2[k + 1]) : oracle::kNaN);
        if (ok2) valid.push_back(t.order2.back());
    }
    if (!valid.empty()) {
        std::sort(valid.begin(), valid.end());
        const std::size_t m = valid.size();
        t.order = m % 2 ? valid[m / 2] : 0.5 * (valid[m / 2 - 1] + valid[m / 2]);
    }
    t.passed = valid.size() >= 2 && t.order >= 1.8 && t.order <= 2.2;
    return t;
}

StepBound admissibleStep(const problems::Problem& p, const Vec& z, const Options& options) {
    const optim::H8Params h8 = h8Of(options.direction);
    StepBound b;
    b.zeta = std::isfinite(options.step.zeta) ? options.step.zeta : oracleZeta(options, p, h8).value_or(0.0);
    b.factor = optim::admissibleStepFactor(h8.c1p, h8.c2p, b.zeta);
    b.lipschitz = options.step.lipschitz > 0 ? options.step.lipschitz : oracle::estimateCurvature(p, z).lipschitz;
    b.tMax = b.factor / b.lipschitz;
    return b;
}

}  // namespace simopt
