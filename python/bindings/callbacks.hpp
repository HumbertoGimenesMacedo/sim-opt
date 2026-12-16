// Parts of the method written in Python: search directions and tolerance controllers. The C++
// engine runs without the GIL; every member that touches a Python object takes it back.
#pragma once

#include <nanobind/nanobind.h>

#include <memory>
#include <string>

#include "simopt/optim/direction.hpp"
#include "simopt/oracle/tolerance.hpp"

namespace simopt::python {

namespace nb = nanobind;

nb::object toNumpy(const Vec& v);
Vec toVec(nb::handle h, const char* what);

/// A reference to a Python object that C++ code may copy and drop without the GIL.
using SharedObject = std::shared_ptr<nb::object>;
inline SharedObject share(nb::object o) {
    return SharedObject(new nb::object(std::move(o)), [](nb::object* p) {
        nb::gil_scoped_acquire gil;
        delete p;
    });
}

/// The name of a callable or of the class of an object, for the run record.
inline std::string describeObject(nb::handle h) {
    nb::object o = nb::getattr(h, "__name__", nb::none());
    if (o.is_none()) o = h.type().attr("__name__");
    return nb::cast<std::string>(nb::str(o));
}

/// A direction written in Python: a callable rule(k, z, grad) -> s, or an object with
/// propose(k, z, grad) and, optionally, observe(s, y) and reset(n) (called before a run).
class PyDirection final : public optim::DirectionRule {
public:
    PyDirection(SharedObject rule, std::size_t n) : rule_(std::move(rule)), n_(n) {
        nb::gil_scoped_acquire gil;
        object_ = nb::hasattr(*rule_, "propose");
        observes_ = object_ && nb::hasattr(*rule_, "observe");
        name_ = describeObject(*rule_);
        if (object_ && nb::hasattr(*rule_, "reset")) rule_->attr("reset")(n);
    }
    void propose(const optim::IterState& it, Vec& s) override {
        nb::gil_scoped_acquire gil;
        nb::object z = toNumpy(it.z), g = toNumpy(it.grad);
        s = toVec(object_ ? rule_->attr("propose")(it.k, z, g) : (*rule_)(it.k, z, g), "direction");
        if (s.size() != n_)
            throw nb::value_error(("direction: expected " + std::to_string(n_) + " entries, got " +
                                   std::to_string(s.size()))
                                      .c_str());
    }
    void observe(const Vec& s, const Vec& y, const optim::PairInfo&) override {
        if (!observes_) return;
        nb::gil_scoped_acquire gil;
        rule_->attr("observe")(toNumpy(s), toNumpy(y));
    }
    std::string describe() const override { return "python:" + name_; }

private:
    SharedObject rule_;
    std::size_t n_;
    bool object_ = false, observes_ = false;
    std::string name_;
};

/// gamma written in Python: rule(k, prev_grad_norm, zeta) -> (gamma1, gamma2).
class PyGamma final : public oracle::ToleranceController {
public:
    explicit PyGamma(SharedObject rule) : rule_(std::move(rule)) {
        nb::gil_scoped_acquire gil;
        name_ = describeObject(*rule_);
    }
    oracle::ToleranceTargets targets(const oracle::OracleRequest& req, oracle::ProbeContext&) override {
        nb::gil_scoped_acquire gil;
        const Vec g = toVec((*rule_)(req.k, req.prevGradNorm, req.zeta), "gamma");
        if (g.size() != 2 || !(g[0] > 0.0) || !(g[1] > 0.0))
            throw nb::value_error("gamma: the rule must return two positive numbers (gamma1, gamma2)");
        return {g[0], g[1], {}, {}};
    }
    std::string describe() const override { return "python:" + name_; }

private:
    SharedObject rule_;
    std::string name_;
};

/// The factories stored in Options; they remember the Python object, so that it can be read back.
struct PyDirectionFactory {
    SharedObject rule;
    std::unique_ptr<optim::DirectionRule> operator()(std::size_t n) const {
        return std::make_unique<PyDirection>(rule, n);
    }
};
struct PyGammaFactory {
    SharedObject rule;
    std::unique_ptr<oracle::ToleranceController> operator()(const problems::Problem&) const {
        return std::make_unique<PyGamma>(rule);
    }
};
/// The Python object behind a factory, or None.
template <class Factory, class Function>
nb::object ruleOf(const Function& f) {
    const Factory* t = f.template target<Factory>();
    return t ? nb::object(*t->rule) : nb::none();
}

}  // namespace simopt::python
