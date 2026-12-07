// Python bindings of SimOpt (nanobind): the library API (minimize, Options, checks, noisy data,
// Tikhonov, the discrepancy principle), the problems of the thesis and of the gallery, the
// command-line configuration layer (run), and problems written in Python.
//
// Vectors cross the boundary as NumPy float64 arrays (any 1-D sequence of numbers is accepted).
// The optimization runs without the GIL; it is taken back only to call Python code (a problem
// written in Python, an iteration callback) and every 1024 iterations to check for Ctrl-C.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>

#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "simopt/app/config.hpp"
#include "simopt/app/runner.hpp"
#include "simopt/inverse.hpp"
#include "simopt/minimize.hpp"
#include "simopt/problems/tikhonov.hpp"
#include "simopt/tools.hpp"
#include "simopt/version.hpp"

namespace nb = nanobind;
using namespace nb::literals;

// ---- simopt::Vec <-> NumPy ----
namespace nanobind::detail {
template <>
struct type_caster<simopt::Vec> {
    NB_TYPE_CASTER(simopt::Vec, const_name("numpy.typing.ArrayLike"))

    bool from_python(handle src, uint8_t, cleanup_list*) noexcept {
        // a contiguous 1-D float64 array: one copy, no Python calls per element
        using Arr = ndarray<const double, ndim<1>, device::cpu, c_contig>;
        make_caster<Arr> arr;
        if (arr.from_python(src, 0, nullptr)) {
            const Arr& a = arr.value;
            value.assign(a.data(), a.data() + a.shape(0));
            return true;
        }
        if (PyUnicode_Check(src.ptr()) || PyBytes_Check(src.ptr())) return false;
        PyObject* seq = PySequence_Fast(src.ptr(), "");
        if (!seq) {
            PyErr_Clear();
            return false;
        }
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        PyObject** items = PySequence_Fast_ITEMS(seq);
        value.resize(static_cast<std::size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            const double v = PyFloat_AsDouble(items[i]);
            if (v == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
                Py_DECREF(seq);
                return false;
            }
            value[static_cast<std::size_t>(i)] = v;
        }
        Py_DECREF(seq);
        return true;
    }

    template <typename T>
    static handle from_cpp(T&& v, rv_policy, cleanup_list*) noexcept {
        try {
            const std::size_t n = v.size();
            double* data = new double[n > 0 ? n : 1];
            if (n > 0) std::memcpy(data, v.data(), n * sizeof(double));
            capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
            std::size_t shape[1] = {n};
            return ndarray<numpy, double, ndim<1>>(data, 1, shape, owner).cast().release();
        } catch (const std::exception& e) {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            return handle();
        }
    }
};
}  // namespace nanobind::detail

namespace simopt::python {
namespace {

using problems::Problem;
using json = app::json;

nb::object toNumpy(const Vec& v) {
    return nb::steal(nb::detail::make_caster<Vec>::from_cpp(v, nb::rv_policy::move, nullptr));
}

Vec toVec(nb::handle h, const char* what) {
    nb::detail::make_caster<Vec> c;
    if (!c.from_python(h, 0, nullptr))
        throw nb::type_error((std::string(what) + ": expected a 1-D sequence of numbers").c_str());
    return std::move(c.value);
}

// ---- JSON <-> Python, through the json module (configurations are small) ----
json toJson(nb::handle obj) {
    nb::object dumps = nb::module_::import_("json").attr("dumps");
    return json::parse(nb::cast<std::string>(dumps(obj)));
}
nb::object fromJson(const json& j) {
    nb::object loads = nb::module_::import_("json").attr("loads");
    return loads(j.dump());
}

// ---- a problem written in Python ----

/// Calls into a Python object that follows the problem protocol (see simopt.PythonProblem):
///     design_dim() -> int
///     make_state() -> any object              (optional; None when absent)
///     solve_state(z, tol, state) -> residual | (residual, iterations) | SolveReport
///     solve_adjoint(z, tol, state) -> same
///     objective(z, state) -> float
///     gradient(z, state) -> array
/// and, optionally, name(), state_dim(), error_constants(z), solve_exact(z, state),
/// constant_hessian(), reset_warm_start(state, equation), measurements(), set_data(d),
/// predictions(state), state_field(state), describe(), suggested_step().
class PyProblem final : public Problem {
public:
    explicit PyProblem(nb::object obj) : obj_(std::move(obj)) {
        if (!nb::hasattr(obj_, "design_dim")) throw nb::type_error("a problem needs design_dim()");
        for (const char* m : {"solve_state", "solve_adjoint", "objective", "gradient"})
            if (!nb::hasattr(obj_, m)) throw nb::type_error((std::string("a problem needs ") + m + "()").c_str());
        n_ = nb::cast<std::size_t>(obj_.attr("design_dim")());
        name_ = has("name") ? nb::cast<std::string>(obj_.attr("name")()) : std::string("python");
        stateDim_ = has("state_dim") ? nb::cast<std::size_t>(obj_.attr("state_dim")()) : 0;
        constants_ = has("error_constants");
        exact_ = has("solve_exact");
        constantHessian_ = has("constant_hessian") && nb::cast<bool>(obj_.attr("constant_hessian")());
        if (has("suggested_step")) suggested_ = nb::cast<double>(obj_.attr("suggested_step")());
        // looked up once: the members below are called during the run, without the GIL
        makeState_ = has("make_state");
        resetWarm_ = has("reset_warm_start");
        stateField_ = has("state_field");
        measurements_ = has("measurements");
        setData_ = has("set_data");
        predictions_ = has("predictions");
        describe_ = has("describe");
    }
    ~PyProblem() override {
        nb::gil_scoped_acquire gil;
        obj_.reset();
    }

    std::string name() const override { return name_; }
    std::size_t designDim() const override { return n_; }
    std::size_t stateDim() const override { return stateDim_; }

    std::unique_ptr<problems::Workspace> makeWorkspace() const override {
        nb::gil_scoped_acquire gil;
        auto w = std::make_unique<Ws>();
        w->state = fresh();
        return w;
    }
    SolveReport solveState(const Vec& z, const SolveControl& ctl, problems::Workspace& w) const override {
        return solve("solve_state", z, ctl, w);
    }
    SolveReport solveAdjoint(const Vec& z, const SolveControl& ctl, problems::Workspace& w) const override {
        return solve("solve_adjoint", z, ctl, w);
    }
    void reducedGradient(const Vec& z, const problems::Workspace& w, Vec& g) const override {
        nb::gil_scoped_acquire gil;
        g = toVec(obj_.attr("gradient")(toNumpy(z), st(w)), "gradient()");
        if (g.size() != n_) throw nb::value_error("gradient() returned a vector of the wrong size");
    }
    double objective(const Vec& z, const problems::Workspace& w) const override {
        nb::gil_scoped_acquire gil;
        return nb::cast<double>(obj_.attr("objective")(toNumpy(z), st(w)));
    }
    bool constantHessian() const override { return constantHessian_; }
    bool providesErrorConstants() const override { return constants_; }
    std::optional<ErrorConstants> errorConstants(const Vec& z) const override {
        if (!constants_) return std::nullopt;
        nb::gil_scoped_acquire gil;
        nb::object r = obj_.attr("error_constants")(toNumpy(z));
        if (r.is_none()) return std::nullopt;
        ErrorConstants c;
        if (nb::isinstance<nb::dict>(r)) {
            nb::dict d = nb::borrow<nb::dict>(r);
            c.state = nb::cast<double>(d["state"]);
            c.adjoint = nb::cast<double>(d["adjoint"]);
            if (d.contains("depends_on_z")) c.dependsOnZ = nb::cast<bool>(d["depends_on_z"]);
            if (d.contains("quadratic")) c.quadratic = nb::cast<double>(d["quadratic"]);
            if (d.contains("state_gain")) c.stateGain = nb::cast<double>(d["state_gain"]);
            if (d.contains("grad_norm")) c.gradNorm = nb::cast<double>(d["grad_norm"]);
        } else {
            nb::sequence s = nb::borrow<nb::sequence>(r);
            c.state = nb::cast<double>(s[0]);
            c.adjoint = nb::cast<double>(s[1]);
        }
        return c;
    }
    bool providesExactSolve() const override { return exact_; }
    bool solveExact(const Vec& z, problems::Workspace& w) const override {
        if (!exact_) return false;
        nb::gil_scoped_acquire gil;
        nb::object r = obj_.attr("solve_exact")(toNumpy(z), st(w));
        return r.is_none() || nb::cast<bool>(r);
    }
    std::optional<double> suggestedStep() const override { return suggested_; }

    void resetWarmStart(problems::Workspace& w, problems::Equation eq) const override {
        nb::gil_scoped_acquire gil;
        if (resetWarm_)
            obj_.attr("reset_warm_start")(st(w), eq == problems::Equation::State ? "state" : "adjoint");
        else
            static_cast<Ws&>(w).state = fresh();
    }
    using Problem::resetWarmStart;

    problems::Field stateField(const problems::Workspace& w) const override {
        if (!stateField_) return {};
        nb::gil_scoped_acquire gil;
        problems::Field f;
        f.name = "u";
        f.values = toVec(obj_.attr("state_field")(st(w)), "state_field()");
        f.rows = static_cast<int>(f.values.size());
        f.cols = 1;
        return f;
    }
    problems::Measurements measurements() const override {
        if (!measurements_) return {};
        nb::gil_scoped_acquire gil;
        nb::object r = obj_.attr("measurements")();
        problems::Measurements m;
        if (nb::isinstance<nb::dict>(r)) {
            nb::dict d = nb::borrow<nb::dict>(r);
            m.target = toVec(d["target"], "measurements()['target']");
            if (d.contains("index"))
                for (double v : toVec(d["index"], "measurements()['index']")) m.index.push_back(static_cast<int>(v));
            if (d.contains("x")) m.x = toVec(d["x"], "measurements()['x']");
            if (d.contains("y")) m.y = toVec(d["y"], "measurements()['y']");
        } else {
            m.target = toVec(r, "measurements()");
        }
        return m;
    }
    bool setData(const Vec& target) override {
        if (!setData_) return false;
        nb::gil_scoped_acquire gil;
        nb::object r = obj_.attr("set_data")(toNumpy(target));
        return r.is_none() || nb::cast<bool>(r);
    }
    void predictions(const problems::Workspace& w, Vec& out) const override {
        if (!predictions_) return Problem::predictions(w, out);
        nb::gil_scoped_acquire gil;
        out = toVec(obj_.attr("predictions")(st(w)), "predictions()");
    }
    std::vector<std::pair<std::string, std::string>> describe() const override {
        std::vector<std::pair<std::string, std::string>> out;
        if (!describe_) return out;
        nb::gil_scoped_acquire gil;
        nb::dict d = nb::cast<nb::dict>(obj_.attr("describe")());
        for (auto [k, v] : d) out.emplace_back(nb::cast<std::string>(nb::str(k)), nb::cast<std::string>(nb::str(v)));
        return out;
    }

private:
    struct Ws final : problems::Workspace {
        nb::object state;
        ~Ws() override {
            nb::gil_scoped_acquire gil;
            state.reset();
        }
    };
    bool has(const char* m) const { return nb::hasattr(obj_, m); }
    nb::object fresh() const { return makeState_ ? obj_.attr("make_state")() : nb::none(); }
    static nb::handle st(const problems::Workspace& w) { return static_cast<const Ws&>(w).state; }

    SolveReport solve(const char* method, const Vec& z, const SolveControl& ctl, problems::Workspace& w) const {
        nb::gil_scoped_acquire gil;
        nb::object r = obj_.attr(method)(toNumpy(z), ctl.tol, st(w));
        SolveReport rep;
        if (nb::isinstance<SolveReport>(r)) {
            rep = nb::cast<SolveReport>(r);
        } else if (nb::isinstance<nb::tuple>(r) || nb::isinstance<nb::list>(r)) {
            nb::sequence s = nb::borrow<nb::sequence>(r);
            rep.residual = nb::cast<double>(s[0]);
            if (nb::len(s) > 1) rep.iters = nb::cast<long>(s[1]);
        } else {
            rep.residual = nb::cast<double>(r);
        }
        if (!std::isfinite(rep.residual))
            rep.status = SolveStatus::Diverged;
        else if (!(rep.residual < ctl.tol))
            rep.status = SolveStatus::MaxIterations;
        return rep;
    }

    nb::object obj_;
    std::size_t n_ = 0, stateDim_ = 0;
    std::string name_;
    bool constants_ = false, exact_ = false, constantHessian_ = false;
    bool makeState_ = false, resetWarm_ = false, stateField_ = false, measurements_ = false, setData_ = false,
         predictions_ = false, describe_ = false;
    std::optional<double> suggested_;
};

/// A SimOpt problem, or a Python object following the problem protocol (wrapped).
std::shared_ptr<Problem> asProblem(nb::handle h) {
    if (nb::isinstance<Problem>(h)) return nb::cast<std::shared_ptr<Problem>>(h);
    return std::make_shared<PyProblem>(nb::borrow(h));
}

// ---- problems by name: the thesis problems and the gallery, as on the command line ----
json problemDefaults(const std::string& type) { return app::presetDefaults("recommended", type, "ibfgs"); }

std::shared_ptr<Problem> problemByName(const std::string& type, nb::kwargs params) {
    json d = problemDefaults(type);
    json section = d.at("problem");
    for (auto [k, v] : params) {
        const std::string key = nb::cast<std::string>(k);
        if (!section.contains(key)) {
            std::string keys;
            for (const auto& [name, _] : section.items())
                if (name != "type") keys += (keys.empty() ? "" : ", ") + name;
            throw nb::key_error(("problem '" + type + "' has no parameter '" + key + "' (" + keys + ")").c_str());
        }
        section[key] = toJson(v);
    }
    return app::buildProblem(section);
}

nb::dict describeDict(const Problem& p) {
    nb::dict d;
    for (const auto& [k, v] : p.describe()) d[nb::str(k.c_str())] = nb::str(v.c_str());
    return d;
}

nb::dict measurementsDict(const Problem& p) {
    const problems::Measurements m = p.measurements();
    nb::dict d;
    Vec idx(m.index.begin(), m.index.end());
    d["index"] = toNumpy(idx);
    d["x"] = toNumpy(m.x);
    d["y"] = toNumpy(m.y);
    d["target"] = toNumpy(m.target);
    return d;
}

nb::object constantsDict(const std::optional<ErrorConstants>& c) {
    if (!c) return nb::none();
    nb::dict d;
    d["state"] = c->state;
    d["adjoint"] = c->adjoint;
    d["depends_on_z"] = c->dependsOnZ;
    d["quadratic"] = c->quadratic;
    d["state_gain"] = c->stateGain;
    d["grad_norm"] = c->gradNorm;
    return d;
}

nb::object matrix(const Mat& a) {
    const std::size_t n = a.size();
    double* data = new double[n * n > 0 ? n * n : 1];
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) data[i * n + j] = a(i, j);
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    std::size_t shape[2] = {n, n};
    return nb::ndarray<nb::numpy, double, nb::ndim<2>>(data, 2, shape, owner).cast();
}

// ---- runs ----

/// What a Python callback receives at an iterate.
struct Iterate {
    int k = 0;
    Vec z;
    double objective = 0.0, gradNorm = 0.0, step = 0.0, elapsed = 0.0;
    bool fallback = false;
};

void checkSignals() {
    nb::gil_scoped_acquire gil;
    if (PyErr_CheckSignals() != 0) throw nb::python_error();
}

Result runMinimizer(Minimizer& m, const Vec& z0, nb::object callback, int every) {
    if (!callback.is_none()) {
        if (every < 1) throw nb::value_error("every must be >= 1");
        // copies of the std::function (made without the GIL) share one reference to the callable
        std::shared_ptr<nb::object> fn(new nb::object(std::move(callback)), [](nb::object* o) {
            nb::gil_scoped_acquire gil;
            delete o;
        });
        m.onIteration(
            [fn](const IterationEvent& e) {
                nb::gil_scoped_acquire gil;
                if (PyErr_CheckSignals() != 0) throw nb::python_error();
                Iterate it{e.k, e.z ? *e.z : Vec{}, e.objective, e.gradNorm, e.step, e.elapsed, e.fallback};
                nb::object r = (*fn)(nb::cast(std::move(it)));
                return r.is_none() || nb::cast<bool>(r);
            },
            every);
    }
    m.onIteration(
        [](const IterationEvent&) {
            checkSignals();
            return true;
        },
        1024);
    nb::gil_scoped_release release;
    return m.run(z0);
}

Result minimizePy(nb::handle problem, const Vec& z0, std::optional<Options> options, nb::object callback, int every) {
    auto p = asProblem(problem);
    if (z0.size() != p->designDim())
        throw nb::value_error(
            ("z0 has " + std::to_string(z0.size()) + " entries, the problem " + std::to_string(p->designDim()))
                .c_str());
    Minimizer m(p, options.value_or(Options::ibfgs()));
    // the callback (a Python object) is released with the GIL held, when m goes out of scope
    return runMinimizer(m, z0, std::move(callback), every);
}

nb::object runConfig(nb::handle config, nb::object overrides, bool verbose) {
    std::vector<std::string> ov;
    if (!overrides.is_none())
        for (nb::handle h : overrides) ov.push_back(nb::cast<std::string>(h));
    const json resolved = app::resolve(config.is_none() ? json::object() : toJson(config), ov);
    app::RunOutput out;
    {
        nb::gil_scoped_release release;
        out = app::runExperiment(resolved, verbose);
    }
    return fromJson(out.record);
}

}  // namespace
}  // namespace simopt::python

namespace simopt::app {
void registerGallery();  // apps/simopt/gallery.cpp
}

NB_MODULE(_simopt, m) {
    using namespace simopt;
    using namespace simopt::python;
    m.doc() = "SimOpt: inexact first-order methods for PDE/ODE-constrained optimization (ARTEA + IGDM-D)";
    m.attr("__version__") = SIMOPT_VERSION;
    app::registerGallery();

    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        try {
            std::rethrow_exception(p);
        } catch (const ConfigError& e) {
            PyErr_SetString(PyExc_ValueError, e.what());
        }
    });

    // ---- solves (for problems written in Python) ----
    nb::enum_<SolveStatus>(m, "SolveStatus")
        .value("Converged", SolveStatus::Converged)
        .value("MaxIterations", SolveStatus::MaxIterations)
        .value("Stagnated", SolveStatus::Stagnated)
        .value("Diverged", SolveStatus::Diverged);
    nb::class_<SolveReport>(m, "SolveReport",
                            "What a state or adjoint solve reports: the final residual 2-norm and the work.")
        .def(nb::init<>())
        .def(
            "__init__",
            [](SolveReport* r, double residual, long iters, double work) {
                new (r) SolveReport{};
                r->residual = residual;
                r->iters = iters;
                r->work = work;
            },
            "residual"_a, "iterations"_a = 0, "work"_a = 0.0)
        .def_rw("residual", &SolveReport::residual)
        .def_rw("initial_residual", &SolveReport::initialResidual)
        .def_rw("iterations", &SolveReport::iters)
        .def_rw("status", &SolveReport::status)
        .def_rw("seconds", &SolveReport::seconds)
        .def_rw("work", &SolveReport::work);

    // ---- options ----
    nb::enum_<GammaOptions::Kind>(m, "GammaKind")
        .value("Auto", GammaOptions::Kind::Auto)
        .value("Certified", GammaOptions::Kind::Certified)
        .value("Calibrated", GammaOptions::Kind::Calibrated)
        .value("Fixed", GammaOptions::Kind::Fixed)
        .value("Scheduled", GammaOptions::Kind::Scheduled);
    nb::enum_<OracleOptions::Kind>(m, "OracleKind")
        .value("Artea", OracleOptions::Kind::Artea)
        .value("FixedTolerance", OracleOptions::Kind::FixedTolerance)
        .value("Direct", OracleOptions::Kind::Direct);
    nb::enum_<DirectionOptions::Kind>(m, "DirectionKind")
        .value("SteepestDescent", DirectionOptions::Kind::SteepestDescent)
        .value("Bfgs", DirectionOptions::Kind::Bfgs);
    nb::enum_<StepOptions::Kind>(m, "StepKind")
        .value("Constant", StepOptions::Kind::Constant)
        .value("Diminishing", StepOptions::Kind::Diminishing)
        .value("Theory", StepOptions::Kind::Theory);
    nb::enum_<optim::CurvaturePolicy>(m, "CurvaturePolicy")
        .value("SkipIfNotPositive", optim::CurvaturePolicy::SkipIfNotPositive)
        .value("NoiseAwareSkip", optim::CurvaturePolicy::NoiseAwareSkip)
        .value("PowellDamping", optim::CurvaturePolicy::PowellDamping)
        .value("LegacyHeuristic", optim::CurvaturePolicy::LegacyHeuristic);
    nb::enum_<optim::InitialScaling>(m, "InitialScaling")
        .value("Identity", optim::InitialScaling::Identity)
        .value("ShannoPhua", optim::InitialScaling::ShannoPhua);

    nb::class_<oracle::CertifiedGamma::Options>(m, "CertifiedGammaOptions")
        .def(nb::init<>())
        .def_rw("safety", &oracle::CertifiedGamma::Options::safety)
        .def_rw("cost_split", &oracle::CertifiedGamma::Options::costSplit)
        .def_rw("max_inflation", &oracle::CertifiedGamma::Options::maxInflation);
    nb::class_<oracle::CalibratedGamma::Options>(m, "CalibratedGammaOptions")
        .def(nb::init<>())
        .def_rw("safety", &oracle::CalibratedGamma::Options::safety)
        .def_rw("d_margin", &oracle::CalibratedGamma::Options::dMargin)
        .def_rw("first_probe_gap", &oracle::CalibratedGamma::Options::firstProbeGap)
        .def_rw("probe_growth", &oracle::CalibratedGamma::Options::probeGrowth)
        .def_rw("loose_factor", &oracle::CalibratedGamma::Options::looseFactor)
        .def_rw("gamma_min", &oracle::CalibratedGamma::Options::gammaMin)
        .def_rw("gamma_max", &oracle::CalibratedGamma::Options::gammaMax)
        .def_rw("max_change", &oracle::CalibratedGamma::Options::maxChange)
        .def_rw("cost_split", &oracle::CalibratedGamma::Options::costSplit)
        .def_rw("error_feedback", &oracle::CalibratedGamma::Options::errorFeedback)
        .def_rw("feedback_target", &oracle::CalibratedGamma::Options::feedbackTarget);
    nb::class_<GammaOptions>(m, "GammaOptions")
        .def(nb::init<>())
        .def_rw("kind", &GammaOptions::kind)
        .def_rw("certified", &GammaOptions::certified)
        .def_rw("calibrated", &GammaOptions::calibrated)
        .def_rw("gamma1", &GammaOptions::gamma1)
        .def_rw("gamma2", &GammaOptions::gamma2)
        .def_rw("schedule", &GammaOptions::schedule, "Scheduled: gamma_i * schedule(k)")
        .def_rw("schedule_name", &GammaOptions::scheduleName);
    nb::class_<oracle::ArteaParams>(m, "ArteaParams")
        .def(nb::init<>())
        .def_rw("rho_R", &oracle::ArteaParams::rhoR)
        .def_rw("rho_psi", &oracle::ArteaParams::rhoPsi)
        .def_rw("floor_R", &oracle::ArteaParams::floorR)
        .def_rw("floor_psi", &oracle::ArteaParams::floorPsi)
        .def_rw("ceil_R", &oracle::ArteaParams::ceilR)
        .def_rw("ceil_psi", &oracle::ArteaParams::ceilPsi)
        .def_rw("initial_tol_R", &oracle::ArteaParams::initialTolR)
        .def_rw("initial_tol_psi", &oracle::ArteaParams::initialTolPsi)
        .def_rw("max_state_tries", &oracle::ArteaParams::maxStateTries)
        .def_rw("max_adjoint_tries", &oracle::ArteaParams::maxAdjointTries)
        .def_rw("solver_max_iters", &oracle::ArteaParams::solverMaxIters);
    nb::class_<OracleOptions>(m, "OracleOptions")
        .def(nb::init<>())
        .def_rw("kind", &OracleOptions::kind)
        .def_rw("artea", &OracleOptions::artea)
        .def_rw("gamma", &OracleOptions::gamma)
        .def_rw("tau_R", &OracleOptions::tauR)
        .def_rw("tau_psi", &OracleOptions::tauPsi);
    nb::class_<optim::BfgsOptions>(m, "BfgsOptions")
        .def(nb::init<>())
        .def_rw("curvature", &optim::BfgsOptions::curvature)
        .def_rw("eps", &optim::BfgsOptions::eps)
        .def_rw("kappa", &optim::BfgsOptions::kappa)
        .def_rw("powell_delta", &optim::BfgsOptions::powellDelta)
        .def_rw("h0", &optim::BfgsOptions::h0)
        .def_rw("reset_after_fallbacks", &optim::BfgsOptions::resetAfterFallbacks);
    nb::class_<optim::H8Params>(m, "H8Params")
        .def(nb::init<>())
        .def(
            "__init__",
            [](optim::H8Params* h, double c1p, double c2p) { new (h) optim::H8Params{.c1p = c1p, .c2p = c2p}; },
            "c1p"_a, "c2p"_a)
        .def_rw("c1p", &optim::H8Params::c1p)
        .def_rw("c2p", &optim::H8Params::c2p)
        .def_rw("c3", &optim::H8Params::c3);
    nb::class_<DirectionOptions>(m, "DirectionOptions")
        .def(nb::init<>())
        .def_rw("kind", &DirectionOptions::kind)
        .def_rw("bfgs", &DirectionOptions::bfgs)
        .def_rw("h8", &DirectionOptions::h8,
                "H.8 constants; None: c1' = c2' = 1 for steepest descent, c1' = 0.8, c2' = 1 otherwise");
    nb::class_<StepOptions>(m, "StepOptions")
        .def(nb::init<>())
        .def_rw("kind", &StepOptions::kind)
        .def_rw("t", &StepOptions::t)
        .def_rw("b", &StepOptions::b)
        .def_rw("theta", &StepOptions::theta)
        .def_rw("adapt", &StepOptions::adapt)
        .def_rw("zeta", &StepOptions::zeta)
        .def_rw("lipschitz", &StepOptions::lipschitz)
        .def_rw("first_reestimate", &StepOptions::firstReestimate)
        .def_rw("check_admissible", &StepOptions::checkAdmissible);
    nb::class_<optim::StoppingRule>(m, "StoppingRule")
        .def(nb::init<>())
        .def_rw("grad_tol", &optim::StoppingRule::gradTol)
        .def_rw("max_iters", &optim::StoppingRule::maxIters)
        .def_rw("max_seconds", &optim::StoppingRule::maxSeconds)
        .def_rw("divergence_factor", &optim::StoppingRule::divergenceFactor)
        .def_rw("stop_if_not_certified", &optim::StoppingRule::stopIfNotCertified)
        .def_rw("discrepancy", &optim::StoppingRule::discrepancy,
                "> 0: stop at the first iterate with ||P u(z_k) - d||_2 <= discrepancy (tau * delta)");
    nb::class_<Options>(m, "Options",
                        "Every choice of the method. Options() is IBFGS (ARTEA + BFGS); see also igd() and gd().")
        .def(nb::init<>())
        .def_rw("oracle", &Options::oracle)
        .def_rw("direction", &Options::direction)
        .def_rw("step", &Options::step)
        .def_rw("stop", &Options::stop)
        .def_static("ibfgs", &Options::ibfgs, "ARTEA + BFGS (the default)")
        .def_static("igd", &Options::igd, "ARTEA + steepest descent")
        .def_static("gd", &Options::gd, "exact gradients (tight fixed tolerances) + steepest descent: the baseline");

    // ---- results ----
    nb::class_<Iterate>(m, "Iterate", "What an iteration callback receives.")
        .def_ro("k", &Iterate::k)
        .def_ro("z", &Iterate::z)
        .def_ro("objective", &Iterate::objective)
        .def_ro("grad_norm", &Iterate::gradNorm)
        .def_ro("step", &Iterate::step)
        .def_ro("elapsed", &Iterate::elapsed)
        .def_ro("fallback", &Iterate::fallback)
        .def("__repr__", [](const Iterate& i) {
            return "Iterate(k=" + std::to_string(i.k) + ", objective=" + std::to_string(i.objective) +
                ", grad_norm=" + std::to_string(i.gradNorm) + ")";
        });
    nb::class_<Result>(m, "Result")
        .def_prop_ro("z", [](const Result& r) { return r.summary.z; })
        .def_prop_ro("converged", [](const Result& r) { return r.summary.converged; })
        .def_prop_ro("stop", [](const Result& r) { return std::string(instrument::toString(r.summary.reason)); })
        .def_prop_ro("iterations", [](const Result& r) { return r.summary.iterations; })
        .def_prop_ro("objective", [](const Result& r) { return r.summary.objective; })
        .def_prop_ro("grad_norm", [](const Result& r) { return r.summary.gradNorm; })
        .def_prop_ro("seconds", [](const Result& r) { return r.summary.seconds; })
        .def_prop_ro("cpu_seconds", [](const Result& r) { return r.summary.cpuSeconds; })
        .def_prop_ro("state_solves", [](const Result& r) { return r.summary.stateSolves; })
        .def_prop_ro("adjoint_solves", [](const Result& r) { return r.summary.adjointSolves; })
        .def_prop_ro("state_iters", [](const Result& r) { return r.summary.stateIters; })
        .def_prop_ro("adjoint_iters", [](const Result& r) { return r.summary.adjointIters; })
        .def_prop_ro("fallbacks", [](const Result& r) { return r.summary.fallbacks; })
        .def_prop_ro("uncertified", [](const Result& r) { return r.summary.uncertified; })
        .def_prop_ro("probe_gradients", [](const Result& r) { return r.summary.probeGradients; })
        .def_prop_ro("step_initial", [](const Result& r) { return r.summary.stepInitial; })
        .def_prop_ro("step_final", [](const Result& r) { return r.summary.stepFinal; })
        .def_prop_ro("lipschitz_initial", [](const Result& r) { return r.summary.lipschitzInitial; })
        .def_prop_ro("lipschitz_final", [](const Result& r) { return r.summary.lipschitzFinal; })
        .def_prop_ro("data_residual", [](const Result& r) { return r.summary.dataResidual; })
        .def_ro("oracle", &Result::oracle)
        .def_ro("gamma", &Result::gamma)
        .def_ro("direction", &Result::direction)
        .def_prop_ro("warnings",
                     [](const Result& r) {
                         nb::list l;
                         for (const auto& w : r.warnings) l.append(nb::str(w.c_str()));
                         return l;
                     })
        .def("__repr__", [](const Result& r) {
            return std::string("Result(stop='") + instrument::toString(r.summary.reason) +
                "', iterations=" + std::to_string(r.summary.iterations) +
                ", objective=" + std::to_string(r.summary.objective) +
                ", grad_norm=" + std::to_string(r.summary.gradNorm) + ")";
        });

    // ---- problems ----
    nb::class_<problems::Problem>(
        m, "Problem", "A problem as the engine sees it: built by simopt.problem(), simopt.wrap(), simopt.tikhonov().")
        .def_prop_ro("name", &problems::Problem::name)
        .def_prop_ro("design_dim", &problems::Problem::designDim)
        .def_prop_ro("state_dim", &problems::Problem::stateDim)
        .def_prop_ro("provides_error_constants", &problems::Problem::providesErrorConstants)
        .def_prop_ro("provides_exact_solve", &problems::Problem::providesExactSolve)
        .def_prop_ro("constant_hessian", &problems::Problem::constantHessian)
        .def("describe", &describeDict, "parameters of the run record")
        .def("measurements", &measurementsDict, "index, x, y and target (the data) of the misfit")
        .def("set_data", &problems::Problem::setData, "data"_a,
             "replace the data (same size as measurements()['target']); False if the problem does not support it")
        .def(
            "error_constants",
            [](const problems::Problem& p, const Vec& z) { return constantsDict(p.errorConstants(z)); }, "z"_a,
            "constants of the gradient-error bound at z (certified gamma), or None")
        .def("__repr__", [](const problems::Problem& p) {
            return "Problem('" + p.name() + "', design_dim=" + std::to_string(p.designDim()) + ")";
        });

    m.def("problem", &problemByName, "type"_a, "params"_a,
          "A built-in problem by name (ode, laplace and the gallery: beam, heat_source, plume, conductivity,\n"
          "reaction, ode_experiments), with the parameters of its configuration section as keywords,\n"
          "e.g. simopt.problem('conductivity', z_true=[...]).");
    m.def(
        "problem_types",
        []() {
            nb::list l;
            for (const auto& n : app::problemTypeNames()) l.append(nb::str(n.c_str()));
            return l;
        },
        "names accepted by problem()");
    m.def(
        "problem_defaults", [](const std::string& type) { return fromJson(problemDefaults(type).at("problem")); },
        "type"_a, "the parameters of a built-in problem with their default values");
    m.def(
        "default_z0", [](const std::string& type) { return problemDefaults(type).at("z0").get<Vec>(); }, "type"_a,
        "the starting point of a built-in problem used by the command line");
    m.def(
        "wrap", [](nb::handle obj) { return asProblem(obj); }, "problem"_a,
        "A Python object following the problem protocol as a simopt.Problem (minimize() wraps it on the fly).");

    // ---- minimize ----
    m.def("minimize", &minimizePy, "problem"_a, "z0"_a, "options"_a = nb::none(), "callback"_a = nb::none(),
          "every"_a = 1,
          "Minimize the reduced objective from z0 with IGDM-D and an inexact oracle.\n\n"
          "problem: a simopt.Problem or a Python object following the problem protocol.\n"
          "callback(iterate) is called every `every` iterations; return False to stop.");

    // ---- checks ----
    nb::class_<GradientCheck>(m, "GradientCheck")
        .def_ro("adjoint", &GradientCheck::adjoint)
        .def_ro("finite_difference", &GradientCheck::finiteDifference)
        .def_ro("relative_error", &GradientCheck::relativeError);
    nb::class_<TaylorTest>(m, "TaylorTest")
        .def_ro("direction", &TaylorTest::direction)
        .def_ro("slope", &TaylorTest::slope)
        .def_ro("eps", &TaylorTest::eps)
        .def_ro("r1", &TaylorTest::r1)
        .def_ro("r2", &TaylorTest::r2)
        .def_ro("order1", &TaylorTest::order1)
        .def_ro("order2", &TaylorTest::order2)
        .def_ro("order", &TaylorTest::order)
        .def_ro("direct", &TaylorTest::direct)
        .def_ro("passed", &TaylorTest::passed);
    nb::class_<ReferenceGradient>(m, "ReferenceGradient")
        .def_ro("grad", &ReferenceGradient::grad)
        .def_ro("grad_norm", &ReferenceGradient::gradNorm)
        .def_ro("objective", &ReferenceGradient::objective)
        .def_ro("state_residual", &ReferenceGradient::stateResidual)
        .def_ro("adjoint_residual", &ReferenceGradient::adjointResidual)
        .def_ro("ok", &ReferenceGradient::ok)
        .def_ro("direct", &ReferenceGradient::direct);
    nb::class_<CurvatureEstimate>(m, "CurvatureEstimate")
        .def_prop_ro("hessian", [](const CurvatureEstimate& c) { return matrix(c.hessian); })
        .def_ro("eigenvalues", &CurvatureEstimate::eigenvalues)
        .def_ro("lipschitz", &CurvatureEstimate::lipschitz)
        .def_ro("condition", &CurvatureEstimate::condition)
        .def_ro("gradients", &CurvatureEstimate::gradients);
    nb::class_<StepBound>(m, "StepBound")
        .def_ro("lipschitz", &StepBound::lipschitz)
        .def_ro("factor", &StepBound::factor)
        .def_ro("zeta", &StepBound::zeta)
        .def_ro("t_max", &StepBound::tMax);

    m.def(
        "check_gradient",
        [](nb::handle p, const Vec& z, double tol, double relStep) {
            auto q = asProblem(p);
            return checkGradient(*q, z, tol, relStep);
        },
        "problem"_a, "z"_a, "tol"_a = 1e-12, "rel_step"_a = 1e-6, "adjoint gradient vs central differences of F");
    m.def(
        "taylor_test",
        [](nb::handle p, const Vec& z, const Vec& v, double eps0, int levels, double tol) {
            auto q = asProblem(p);
            return taylorTest(*q, z, v, eps0, levels, tol);
        },
        "problem"_a, "z"_a, "direction"_a = Vec{}, "eps0"_a = 1e-1, "levels"_a = 12, "tol"_a = 1e-12,
        "Taylor test: |F(z + eps v) - F(z) - eps grad F(z)'v| must decrease as eps^2");
    m.def(
        "reference_gradient",
        [](nb::handle p, const Vec& z, double tol) {
            auto q = asProblem(p);
            return referenceGradient(*q, z, tol);
        },
        "problem"_a, "z"_a, "tol"_a = 1e-11, "F(z) and its exact gradient (direct solver when available)");
    m.def(
        "estimate_curvature",
        [](nb::handle p, const Vec& z, double tol, double relStep) {
            auto q = asProblem(p);
            return estimateCurvature(*q, z, tol, relStep);
        },
        "problem"_a, "z"_a, "tol"_a = 1e-11, "rel_step"_a = 1e-4, "Hessian by differences of gradients, spectrum, L");
    m.def(
        "admissible_step",
        [](nb::handle p, const Vec& z, std::optional<Options> o) {
            auto q = asProblem(p);
            return admissibleStep(*q, z, o.value_or(Options{}));
        },
        "problem"_a, "z"_a, "options"_a = nb::none(), "the H.13 bound t <= factor / L on a constant step at z");

    // ---- noisy data and regularization ----
    nb::class_<NoisyData>(m, "NoisyData")
        .def_ro("clean", &NoisyData::clean)
        .def_ro("noisy", &NoisyData::noisy)
        .def_ro("level", &NoisyData::level)
        .def_ro("delta", &NoisyData::delta)
        .def_ro("seed", &NoisyData::seed);
    m.def(
        "add_noise",
        [](nb::handle p, double level, std::uint64_t seed) {
            auto q = asProblem(p);
            return addNoise(*q, level, seed);
        },
        "problem"_a, "level"_a, "seed"_a = 1,
        "Gaussian noise sigma * max|d| * N(0, 1) on the data of the problem (same samples for a seed on every "
        "platform)");
    m.def(
        "data_residual",
        [](nb::handle p, const Vec& z, double tol) {
            auto q = asProblem(p);
            return dataResidual(*q, z, tol);
        },
        "problem"_a, "z"_a, "tol"_a = 1e-12, "||P u(z) - d||_2");
    m.def(
        "tikhonov",
        [](nb::handle p, double alpha, const std::string& op, std::optional<Vec> prior) {
            problems::TikhonovOptions t;
            t.alpha = alpha;
            if (op == "identity")
                t.op = problems::TikhonovOptions::Operator::Identity;
            else if (op == "first_difference")
                t.op = problems::TikhonovOptions::Operator::FirstDifference;
            else
                throw nb::value_error("operator must be 'identity' or 'first_difference'");
            if (prior) t.prior = *prior;
            return problems::tikhonov(asProblem(p), std::move(t));
        },
        "problem"_a, "alpha"_a, "operator"_a = "identity", "prior"_a = nb::none(),
        "F(z) + alpha ||L (z - prior)||^2 with L = I or first differences (certified gamma still holds)");
    nb::class_<DiscrepancyStep>(m, "DiscrepancyStep")
        .def_ro("alpha", &DiscrepancyStep::alpha)
        .def_ro("residual", &DiscrepancyStep::residual)
        .def_ro("start", &DiscrepancyStep::start)
        .def_ro("result", &DiscrepancyStep::result);
    nb::class_<DiscrepancyResult>(m, "DiscrepancyResult")
        .def_prop_ro("path",
                     [](nb::handle self) {
                         const auto& r = nb::cast<const DiscrepancyResult&>(self);
                         nb::list l;
                         for (const auto& s : r.path) l.append(nb::cast(&s, nb::rv_policy::reference_internal, self));
                         return l;
                     })
        .def_ro("chosen", &DiscrepancyResult::chosen)
        .def_ro("found", &DiscrepancyResult::found)
        .def_ro("target", &DiscrepancyResult::target)
        .def_prop_ro("alpha", &DiscrepancyResult::alpha)
        .def_prop_ro("z", [](const DiscrepancyResult& r) { return r.z(); })
        .def_prop_ro("result", [](const DiscrepancyResult& r) { return r.step().result; });
    m.def(
        "discrepancy_principle",
        [](nb::handle p, const Vec& z0, double delta, double tau, double alpha0, double factor, int maxSteps,
           const std::string& op, std::optional<Vec> prior, bool continuation, std::optional<Options> o) {
            DiscrepancyOptions d;
            d.delta = delta;
            d.tau = tau;
            d.alpha0 = alpha0;
            d.factor = factor;
            d.maxSteps = maxSteps;
            d.continuation = continuation;
            if (op == "identity")
                d.regularization.op = problems::TikhonovOptions::Operator::Identity;
            else if (op == "first_difference")
                d.regularization.op = problems::TikhonovOptions::Operator::FirstDifference;
            else
                throw nb::value_error("operator must be 'identity' or 'first_difference'");
            d.regularization.prior = prior ? *prior : z0;
            auto q = asProblem(p);
            nb::gil_scoped_release release;
            return discrepancyPrinciple(q, z0, d, o.value_or(Options{}));
        },
        "problem"_a, "z0"_a, "delta"_a, "tau"_a = 1.1, "alpha0"_a = 1.0, "factor"_a = 0.5, "max_steps"_a = 40,
        "operator"_a = "identity", "prior"_a = nb::none(), "continuation"_a = true, "options"_a = nb::none(),
        "Morozov's alpha: the largest of alpha0, alpha0*factor, ... whose Tikhonov minimizer satisfies\n"
        "||P u(z_alpha) - d||_2 <= tau * delta (prior: z0 unless given).");

    // ---- the command-line configuration layer ----
    m.def("run", &runConfig, "config"_a = nb::none(), "overrides"_a = nb::none(), "verbose"_a = false,
          "Run a configuration as `simopt run` does (dict in the JSON format of configs/, overrides as\n"
          "'a.b=value' strings) and return the run record (the contents of run.json). Writes the run\n"
          "directory only if output.dir is set.");
    m.def(
        "resolve",
        [](nb::handle config, nb::object overrides) {
            std::vector<std::string> ov;
            if (!overrides.is_none())
                for (nb::handle h : overrides) ov.push_back(nb::cast<std::string>(h));
            return fromJson(app::resolve(config.is_none() ? json::object() : toJson(config), ov));
        },
        "config"_a = nb::none(), "overrides"_a = nb::none(), "the fully resolved configuration (presets merged)");
}
