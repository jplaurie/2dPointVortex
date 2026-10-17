#include "compute.h"
#include "dipole.h"
#include "initial_condition.h"
#include "read.h"
#include "timestep.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
void near(double actual, double expected, double tolerance, const char *label) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(label) + " failed");
}
template <typename Function> void rejects(Function function, const char *label) {
    try {
        function();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error(std::string(label) + " was not rejected");
}

void closeEncounterTests() {
    constexpr double inverseTwoPi = 0.5 / std::numbers::pi;
    VortexSystem state(2);
    state.x = {0, 1e-10};
    state.circulation = {1, -1};
    VelocityField velocity;
    PeriodicBoxKernel box(2, 2);
    box.evaluate(state, velocity);
    near(velocity.y[0] / (inverseTwoPi / 1e-10), 1, 1e-12, "close periodic pair");
    if (!std::isfinite(box.hamiltonian(state)))
        throw std::runtime_error("close periodic energy is non-finite");
    state.x[1] = 0;
    rejects([&] { box.evaluate(state, velocity); }, "coincident periodic pair");
    state.x = {0, 1e-10};
    PeriodicXKernel cylinder(2);
    cylinder.evaluate(state, velocity);
    near(velocity.y[0] / (inverseTwoPi / 1e-10), 1, 1e-12, "close singly periodic pair");
    if (!std::isfinite(cylinder.hamiltonian(state)))
        throw std::runtime_error("close singly periodic energy is non-finite");
    state.x[1] = 0;
    rejects([&] { cylinder.evaluate(state, velocity); }, "coincident singly periodic pair");
    state.x = {0.2, 1e-155};
    state.circulation = {1, 1};
    DiskKernel disk(1);
    disk.evaluate(state, velocity);
    near(velocity.x[0], 0, 1e-15, "near-center disk radial velocity");
    near(velocity.y[0], inverseTwoPi * (5 + .2 / .96), 1e-14,
         "near-center disk tangential velocity");
    near(velocity.y[1], inverseTwoPi * (-5 + .2), 1e-14, "near-center source image");
    rejects([] { PeriodicBoxKernel invalid(2, 2, 65); }, "excess periodic layers");
}

void hamiltonianTests() {
    VortexSystem state(4);
    state.x = {-.31, .23, .11, -.14};
    state.y = {-.12, .14, -.29, .32};
    state.circulation = {1, -1, 2, -2};
    InfinitePlaneKernel plane(.05);
    PeriodicXKernel cylinder(2);
    PeriodicBoxKernel box(2, 2);
    DiskKernel disk(1);
    for (const VelocityKernel *kernel :
         {static_cast<const VelocityKernel *>(&plane),
          static_cast<const VelocityKernel *>(&cylinder), static_cast<const VelocityKernel *>(&box),
          static_cast<const VelocityKernel *>(&disk)}) {
        VelocityField velocity;
        kernel->evaluate(state, velocity);
        constexpr double h = 1e-6;
        for (std::size_t i = 0; i < state.size(); ++i) {
            auto plus = state, minus = state;
            plus.x[i] += h;
            minus.x[i] -= h;
            const double dx = (kernel->hamiltonian(plus) - kernel->hamiltonian(minus)) / (2 * h);
            plus = state;
            minus = state;
            plus.y[i] += h;
            minus.y[i] -= h;
            const double dy = (kernel->hamiltonian(plus) - kernel->hamiltonian(minus)) / (2 * h);
            near(velocity.x[i], dy / state.circulation[i], 2e-8, "Hamiltonian u derivative");
            near(velocity.y[i], -dx / state.circulation[i], 2e-8, "Hamiltonian v derivative");
        }
        auto evolved = state;
        RungeKuttaIntegrator integrator(state.size());
        for (int step = 0; step < 100; ++step)
            integrator.rk4Step(evolved, 1e-4, *kernel);
        near(kernel->hamiltonian(evolved), kernel->hamiltonian(state), 1e-10,
             "multi-vortex Hamiltonian conservation");
    }
}

class NonFiniteKernel : public VelocityKernel {
  public:
    void evaluateRange(const std::vector<double> &x, const std::vector<double> &,
                       const std::vector<double> &, VelocityField &v, std::size_t,
                       std::size_t) const override {
        v.resize(x.size());
        for (double &value : v.x)
            value = std::numeric_limits<double>::quiet_NaN();
    }
    double hamiltonian(const VortexSystem &) const override { return 0; }
};

void invalidNumericTests() {
    VortexSystem state(1);
    state.circulation[0] = 1;
    NonFiniteKernel bad;
    RungeKuttaIntegrator rk(1);
    SimParams params;
    rejects([&] { rk.dopri5Step(state, .01, bad, params); }, "NaN adaptive derivative");
    rejects([&] { rk.rk4Step(state, .01, bad); }, "NaN RK4 derivative");
    InfinitePlaneKernel plane;
    rejects([&] { rk.rk4Step(state, 0, plane); }, "zero timestep");
    params.endTime = std::numeric_limits<double>::infinity();
    rejects([&] { params.validate(); }, "infinite end time");
    params = SimParams{};
    params.coreRadius = 1e200;
    rejects([&] { params.validate(); }, "overflowed core radius square");
    params = SimParams{};
    params.boundary = BoundaryKind::periodic_x;
    params.validate();
    params.dipoleRemoval = true;
    params.dipoleReinjection = ReinjectionMode::paired;
    rejects([&] { params.validate(); }, "singly periodic reinjection");
    params = SimParams{};
    params.dipoleRemovalUpper = true;
    rejects([&] { params.validate(); }, "upper removal without dipole removal");
    params.dipoleRemoval = true;
    params.dipoleRemovalDistance = 2.0;
    rejects([&] { params.validate(); }, "upper removal cutoff ordering");
    state.x[0] = std::numeric_limits<double>::quiet_NaN();
    VelocityField velocity;
    rejects([&] { plane.evaluate(state, velocity); }, "non-finite initial position");
    rejects([&] { computeInvariants(state, plane); }, "non-finite invariant position");
}

void generatorValidationTests() {
    InitialConditionOptions options;
    options.count = 2;
    options.minimumSeparation = -1;
    rejects([&] { generateInitialCondition(options); }, "negative generator separation");
    options.minimumSeparation = 0;
    options.circulationMagnitude = std::numeric_limits<double>::infinity();
    rejects([&] { generateInitialCondition(options); }, "infinite generator circulation");
    options.circulationMagnitude = 1;
    options.geometry = InitialGeometry::periodic;
    options.count = 3;
    rejects([&] { generateInitialCondition(options); }, "odd periodic population");
}

void adaptiveDomainTests() {
    VortexSystem state(1);
    state.x[0] = .99;
    state.circulation[0] = 1;
    DiskKernel disk(1);
    SimParams params;
    RungeKuttaIntegrator integrator(1);
    const auto step = integrator.dopri5Step(state, .1, disk, params);
    if (step.rejectedSteps == 0 || !(step.acceptedTimeStep < .1))
        throw std::runtime_error("invalid disk trial was not retried");
    const double angle = step.acceptedTimeStep / (2 * std::numbers::pi * (1 - .99 * .99));
    near(state.x[0], .99 * std::cos(angle), 2e-9, "recovered disk x");
    near(state.y[0], .99 * std::sin(angle), 2e-9, "recovered disk y");
    // Exhausting retries must leave the accepted state intact.
    state.x[0] = .99;
    state.y[0] = 0;
    params.minimumTimeStep = params.maximumTimeStep = .1;
    integrator.invalidateCachedDerivative();
    rejects([&] { integrator.dopri5Step(state, .1, disk, params); }, "minimum disk step");
    near(state.x[0], .99, 0, "failed step preserves x");
    near(state.y[0], 0, 0, "failed step preserves y");
}

void periodicTruncationTests() {
    for (int layers = 0; layers < minimumPeriodicImageLayers; ++layers) {
        rejects([&] { PeriodicBoxKernel box(2, 2, layers); }, "under-resolved periodic kernel");
        SimParams params;
        params.boundary = BoundaryKind::periodic;
        params.periodicImageLayers = layers;
        rejects([&] { params.validate(); }, "under-resolved periodic input");
    }
    VortexSystem state(4);
    state.x = {-.31, .23, .11, -.14};
    state.y = {-.12, .14, -.29, .32};
    state.circulation = {1, -1, 2, -2};
    PeriodicBoxKernel minimum(2, 2, minimumPeriodicImageLayers), reference(2, 2, 16);
    VelocityField a, b;
    minimum.evaluate(state, a);
    reference.evaluate(state, b);
    for (std::size_t i = 0; i < state.size(); ++i) {
        near(a.x[i], b.x[i], 1e-14, "minimum periodic u convergence");
        near(a.y[i], b.y[i], 1e-14, "minimum periodic v convergence");
    }
    auto evolved = state;
    RungeKuttaIntegrator integrator(4);
    for (int i = 0; i < 1000; ++i)
        integrator.rk4Step(evolved, 1e-4, minimum);
    near(minimum.hamiltonian(evolved), minimum.hamiltonian(state), 1e-12,
         "minimum periodic energy conservation");
}

// Independent all-pairs oracle for the documented global closest-first matching.
// Small random and tied inputs exercise stale nearest-neighbor entries, wall images,
// unequal strengths, upper-cutoff reservations, and reinjection event ordering.
void dipoleMatchingTests() {
    std::mt19937_64 random(41234);
    std::uniform_real_distribution<double> unit(-.65, .65);
    for (auto boundary : {BoundaryKind::infinite, BoundaryKind::periodic_x, BoundaryKind::periodic,
                          BoundaryKind::disk}) {
        for (bool upper : {false, true}) {
            for (auto mode :
                 {ReinjectionMode::none, ReinjectionMode::independent, ReinjectionMode::paired}) {
                if (mode != ReinjectionMode::none && !isDisk(boundary) && !isPeriodicY(boundary))
                    continue;
                for (int trial = 0; trial < 50; ++trial) {
                    SimParams params;
                    params.boundary = boundary;
                    params.dipoleRemoval = true;
                    params.dipoleRemovalDistance = .18;
                    params.dipoleRemovalUpper = upper;
                    params.dipoleRemovalUpperDistance = .5;
                    params.dipoleReinjection = mode;
                    VortexSystem input(10 + trial % 23);
                    for (std::size_t i = 0; i < input.size(); ++i) {
                        input.x[i] = trial % 5 ? unit(random) : .125 * (i % 5) - .25;
                        input.y[i] = trial % 5 ? unit(random) : .125 * (i / 5) - .25;
                        input.circulation[i] = (i % 2 ? -1 : 1) * (1.0 + i % 3);
                    }
                    if (isDisk(boundary)) {
                        input.x[0] = .99;
                        input.y[0] = 0;
                    }
                    if (isPeriodicX(boundary) && trial % 7 == 0)
                        for (double &x : input.x)
                            x += 20; // Unwrapped states are valid.
                    using Pair = std::tuple<double, std::size_t, std::size_t>;
                    std::vector<Pair> candidates;
                    for (std::size_t i = 0; i < input.size(); ++i) {
                        for (std::size_t j = i + 1; j < input.size(); ++j) {
                            if (std::signbit(input.circulation[i]) ==
                                std::signbit(input.circulation[j]))
                                continue;
                            if (isPeriodicY(boundary) && mode == ReinjectionMode::none &&
                                input.circulation[i] != -input.circulation[j])
                                continue;
                            double dx = input.x[i] - input.x[j], dy = input.y[i] - input.y[j];
                            if (isPeriodicX(boundary))
                                dx = std::remainder(dx, 2.0);
                            if (isPeriodicY(boundary))
                                dy = std::remainder(dy, 2.0);
                            double d2 = dx * dx + dy * dy;
                            if (upper || d2 < .18 * .18)
                                candidates.emplace_back(d2, i, j);
                        }
                        const double r2 = input.x[i] * input.x[i] + input.y[i] * input.y[i];
                        if (isDisk(boundary) && r2 > 0) {
                            const double d = (1 - r2) / std::sqrt(r2);
                            if (d * d < .18 * .18)
                                candidates.emplace_back(d * d, i, input.size());
                        }
                    }
                    std::sort(candidates.begin(), candidates.end());
                    std::vector<bool> matched(input.size()), removed(input.size());
                    std::vector<Pair> events;
                    std::size_t upperEvents = 0;
                    for (auto [d2, i, j] : candidates) {
                        const bool wall = j == input.size();
                        if (matched[i] || (!wall && matched[j]))
                            continue;
                        matched[i] = true;
                        if (!wall)
                            matched[j] = true;
                        const bool upperEvent = !wall && upper && d2 > .5 * .5;
                        if (!(d2 < .18 * .18) && !upperEvent)
                            continue;
                        removed[i] = true;
                        if (!wall)
                            removed[j] = true;
                        events.emplace_back(d2, i, j);
                        upperEvents += upperEvent;
                    }
                    VortexSystem expected;
                    for (std::size_t i = 0; i < input.size(); ++i)
                        if (!removed[i])
                            expected.pushBack(input.x[i], input.y[i], input.circulation[i]);
                    const std::size_t survivors = expected.size();
                    if (mode != ReinjectionMode::none)
                        for (auto [d2, i, j] : events) {
                            (void)d2;
                            expected.pushBack(0, 0, input.circulation[i]);
                            if (j != input.size())
                                expected.pushBack(0, 0, input.circulation[j]);
                        }
                    auto actual = input;
                    DipoleManager manager(params);
                    const auto count = manager.process(actual);
                    if (actual.circulation != expected.circulation || count != events.size() ||
                        manager.state().removedUpperPairs != upperEvents)
                        throw std::runtime_error(
                            "spatial dipole matching differs from all-pairs oracle");
                    for (std::size_t i = 0; i < survivors; ++i) {
                        near(actual.x[i], expected.x[i], 0, "dipole survivor x");
                        near(actual.y[i], expected.y[i], 0, "dipole survivor y");
                    }
                }
            }
        }
    }
}

void parallelEnergyTests() {
    InitialConditionOptions options;
    options.count = 258;
    const auto state = generateInitialCondition(options);
    InfinitePlaneKernel plane;
    PeriodicXKernel cylinder(2);
    PeriodicBoxKernel box(2, 2);
    DiskKernel disk(2);
    for (const VelocityKernel *kernel :
         {static_cast<const VelocityKernel *>(&plane),
          static_cast<const VelocityKernel *>(&cylinder), static_cast<const VelocityKernel *>(&box),
          static_cast<const VelocityKernel *>(&disk)}) {
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        const double reference = kernel->hamiltonian(state);
#ifdef _OPENMP
        omp_set_num_threads(2);
#endif
        near(kernel->hamiltonian(state), reference, 2e-10, "parallel Hamiltonian reduction");
        auto coincident = state;
        coincident.x[1] = coincident.x[0];
        coincident.y[1] = coincident.y[0];
        rejects([&] { kernel->hamiltonian(coincident); }, "parallel energy singular pair");
    }
}
} // namespace

int main() {
    try {
        closeEncounterTests();
        hamiltonianTests();
        invalidNumericTests();
        generatorValidationTests();
        adaptiveDomainTests();
        periodicTruncationTests();
        dipoleMatchingTests();
        parallelEnergyTests();
        std::cout << "numerical audit tests passed\n";
    } catch (const std::exception &error) {
        std::cerr << "audit test failure: " << error.what() << '\n';
        return 1;
    }
}
