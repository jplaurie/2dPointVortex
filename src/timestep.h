#ifndef POINT_VORTEX_TIMESTEP_H
#define POINT_VORTEX_TIMESTEP_H
#include "compute.h"
#include "params.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace integrator_detail {
inline constexpr std::array<std::array<double, 7>, 7> dopriCoefficients = {
    {{},
     {1.0 / 5.0},
     {3.0 / 40.0, 9.0 / 40.0},
     {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0},
     {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0},
     {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0},
     {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0}}};

// Plain array storage also allows the CUDA error kernel to index the weights.
struct DopriWeights {
    double values[7];
};
inline constexpr DopriWeights dopriErrorWeights = [] {
    constexpr double fourthOrder[] = {
        5179.0 / 57600.0, 0.0,       7571.0 / 16695.0, 393.0 / 640.0, -92097.0 / 339200.0,
        187.0 / 2100.0,   1.0 / 40.0};
    DopriWeights weights{};
    for (std::size_t stage = 0; stage < 7; ++stage)
        weights.values[stage] = dopriCoefficients.back()[stage] - fourthOrder[stage];
    return weights;
}();

class DopriStepSize {
  public:
    DopriStepSize(double minimum, double maximum) : minimum_(minimum), maximum_(maximum) {}

    [[nodiscard]] double suggest(double dt, double error) const {
        const double factor =
            error == 0.0 ? 5.0 : std::clamp(0.9 * std::pow(error, -0.2), 0.2, 5.0);
        return std::clamp(dt * factor, minimum_, maximum_);
    }

    [[nodiscard]] double retry(double dt, double reducedStep, const char *failure) {
        if (dt <= minimum_ || ++rejected_ > 32)
            throw std::runtime_error(failure);
        return std::max(minimum_, reducedStep);
    }

    [[nodiscard]] unsigned rejected() const noexcept { return rejected_; }

  private:
    double minimum_, maximum_;
    unsigned rejected_ = 0;
};
} // namespace integrator_detail

class RungeKuttaIntegrator {
  public:
    explicit RungeKuttaIntegrator(std::size_t vortexCount);
    void rk4Step(VortexSystem &state, double dt, const VelocityKernel &kernel);
    StepResult dopri5Step(VortexSystem &state, double dt, const VelocityKernel &kernel,
                          const SimParams &params);
    // Call after a discrete event changes positions or circulations between timesteps.
    void invalidateCachedDerivative() noexcept { fsalValid_ = false; }

  private:
    PositionField initial_;
    PositionField temporary_;
    std::array<VelocityField, 7> stages_;
    bool fsalValid_ = false; // stages_[0] is the derivative at the current state.
    void ensureSize(const VortexSystem &state);
    void makeStage(std::size_t stage, const std::array<double, 7> &coefficients, double dt);
};
#endif
