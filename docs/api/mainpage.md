# SimOpt API reference

\image html banner_light.png width=100%

**Inexact first-order methods with general directions for PDE/ODE-constrained optimization**:
the reference implementation of the ARTEA gradient oracle and the IGDM-D descent framework from
the doctoral thesis TD008/2026 (ITA/UNIFESP) and the article
[Macedo & Bueno, *Comp. Appl. Math.* **45**, 413 (2026)](https://doi.org/10.1007/s40314-026-03794-2).

This site documents the C++ library. For building, the command line, the results and how to
cite, see the [repository on GitHub](https://github.com/HumbertoGimenesMacedo/sim-opt).

\image html leaks.gif "Finding two gas leaks in a 3-D wind: rates and positions recovered from 120 sensors, while SimOpt sets the accuracy of every GMRES solve." width=100%

## Solve your own problem

\image html workflow_light.png width=100%

Write a plain type with your state and adjoint equations and your own solvers, check its adjoint
gradient, and call simopt::minimize; the [tutorial](#tutorial) goes through it with a complete
example.

```cpp
struct MyProblem {                                    // satisfies simopt::ReducedProblem
    struct State { simopt::Vec u, psi; };
    std::size_t designDim() const;
    State makeState() const;
    simopt::SolveReport solveState(const simopt::Vec& z, const simopt::SolveControl& c, State& s) const;
    simopt::SolveReport solveAdjoint(const simopt::Vec& z, const simopt::SolveControl& c, State& s) const;
    double objective(const simopt::Vec& z, const State& s) const;
    void gradient(const simopt::Vec& z, const State& s, simopt::Vec& g) const;
};

auto check  = simopt::checkGradient(MyProblem{...}, z);   // adjoint vs finite differences
auto taylor = simopt::taylorTest(MyProblem{...}, z);      // remainder of order 2 along a direction
auto result = simopt::minimize(MyProblem{...}, z0);       // IBFGS + ARTEA by default
```

From Python it is the same class with the same members: see the [Python guide](#python).

The [gallery](#gallery) has seven more problems written this way (a beam, a heat source, a plume, a
conductivity, a reaction rate, the thesis ODE made identifiable and two leaks in a 3-D wind), with their solvers,
adjoints and videos.

## The idea in three steps

1. **The oracle.** At the iterate \f$\mathbf{z}_k\f$, ARTEA solves the state and adjoint
   equations only to residuals \f$\mathbf{R}_k\f$ and \f$\mathbf{r}_{\boldsymbol\psi,k}\f$ with
   \f$\|\mathbf{R}_k\|_2 \le \gamma_{1,k} \|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\|_2\f$ and
   \f$\|\mathbf{r}_{\boldsymbol\psi,k}\|_2 \le \gamma_{2,k} \|\overline{\nabla}\widetilde{F}(\mathbf{z}_k)\|_2\f$
   (simopt::oracle::ArteaOracle).
2. **The certificate.** Each problem bounds the gradient error by its residuals,
   \f$\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k) - \nabla\widetilde{F}(\mathbf{z}_k)\|_2 \le D_R \|\mathbf{R}_k\|_2 + D_\psi \|\mathbf{r}_{\boldsymbol\psi,k}\|_2\f$
   (plus a second-order term when the design enters the operator)
   (the problem's `errorConstants`, simopt::ErrorConstants), and the certified controller sets
   \f[
     \gamma_{1,k} = \frac{\hat\zeta\, w}{D_R}, \qquad
     \gamma_{2,k} = \frac{\hat\zeta\,(1 - w)}{D_\psi}, \qquad
     \hat\zeta = \frac{\zeta}{1 + \zeta},
   \f]
   so that H.12, \f$\|\overline{\nabla}\widetilde{F}(\mathbf{z}_k) - \nabla\widetilde{F}(\mathbf{z}_k)\|_2 \le \zeta \|\nabla\widetilde{F}(\mathbf{z}_k)\|_2\f$,
   holds at every iteration (simopt::oracle::CertifiedGamma).
3. **The descent.** IGDM-D takes any direction \f$\mathbf{s}_k\f$ that satisfies H.8 and the step
   of H.13, \f$\mathbf{z}_{k+1} = \mathbf{z}_k + t\,\mathbf{s}_k\f$ (simopt::optim::Igdmd with
   simopt::optim::SteepestDescent or simopt::optim::Bfgs, guarded by simopt::optim::H8Safeguard).

## Library map

The layers depend only on the ones below them; algorithms publish events and never do I/O.

| Layer | Namespace | Main types |
|---|---|---|
| Public API | simopt | simopt::ReducedProblem, simopt::minimize, simopt::Options, simopt::Minimizer, simopt::checkGradient |
| Core | simopt | simopt::Mat, simopt::SolveControl, simopt::SolveReport, simopt::PortableRng |
| Linear algebra | simopt::linalg | simopt::linalg::ToeplitzThomas, SOR in correction form, restarted GMRES with CGS2 |
| Problems | simopt::problems | simopt::problems::Problem, simopt::problems::SecondOrderOde, simopt::problems::Laplace2D |
| Oracles | simopt::oracle | simopt::oracle::GradientOracle, simopt::oracle::ArteaOracle, simopt::oracle::FixedToleranceOracle, simopt::oracle::DirectOracle |
| Tolerance control | simopt::oracle | simopt::oracle::ToleranceController, simopt::oracle::FixedGamma, simopt::oracle::ScheduledGamma, simopt::oracle::CalibratedGamma, simopt::oracle::CertifiedGamma |
| Optimization | simopt::optim | simopt::optim::Igdmd, simopt::optim::DirectionRule, simopt::optim::StepRule, simopt::optim::StoppingRule |
| Instrumentation | simopt::instrument | simopt::instrument::EventBus, simopt::instrument::EventSink, simopt::instrument::IterationEvent |
| Application | simopt::app | simopt::app::Experiment, simopt::app::IterationRecorder, simopt::app::RunOutput |

Every header begins with a description of its contents; the *Files* page lists them.
