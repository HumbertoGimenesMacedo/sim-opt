// The gallery: five stationary inverse problems written against simopt::ReducedProblem, beyond
// the two of the thesis. Each header is self-contained (see common.hpp for the shared pieces).
//
//   Beam          damage in an Euler-Bernoulli beam     certified gamma, SOR
//   HeatSource    a Gaussian heat source in a plate     certified gamma, SOR (2-D)
//   Plume         pollution sources in a wind field     certified gamma, GMRES + Gauss-Seidel
//   Conductivity  k(x) of a bar from temperatures       calibrated gamma, PCG
//   Reaction      reaction rate c(x) of a medium        calibrated gamma, SOR
//
// All state equations are linear in the state u (the setting of the thesis); the design enters
// the right-hand side (Beam, HeatSource, Plume) or the operator (Conductivity, Reaction).
#pragma once

#include "beam.hpp"
#include "conductivity.hpp"
#include "heat_source.hpp"
#include "plume.hpp"
#include "reaction.hpp"

namespace simopt::gallery {
static_assert(ReducedProblem<Beam>);
static_assert(ReducedProblem<HeatSource>);
static_assert(ReducedProblem<Plume>);
static_assert(ReducedProblem<Conductivity>);
static_assert(ReducedProblem<Reaction>);
}  // namespace simopt::gallery
