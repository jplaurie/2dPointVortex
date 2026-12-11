#include "simulation.h"
#include "backend.h"
#include "checkpoint.h"
#include "compute.h"
#include "initial_condition.h"
#include "print.h"
#include "run_output.h"
#include "timestep.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace {

Cadence beginCadence(double time, double interval, Cadence saved, const char *failure) {
    const double nextTime = interval == saved.interval ? saved.nextTime : time + interval;
    if (!std::isfinite(nextTime) || !(nextTime > time))
        throw std::runtime_error(failure);
    return {interval, nextTime};
}

bool advanceWhenDue(Cadence &cadence, double time, double roundingSlack) {
    if (time + roundingSlack < cadence.nextTime)
        return false;
    do {
        const double following = cadence.nextTime + cadence.interval;
        if (!std::isfinite(following) || !(following > cadence.nextTime))
            throw std::runtime_error("scheduled interval cannot advance simulation time");
        cadence.nextTime = following;
    } while (cadence.nextTime <= time);
    return true;
}

double startingTimeStep(const SimParams &params, const Checkpoint &restart, bool restarting) {
    if (restarting)
        return restart.suggestedTimeStep;
    if (params.integrator == IntegratorKind::rk4)
        return params.timeStep;
    return std::clamp(params.timeStep, params.minimumTimeStep, params.maximumTimeStep);
}

OutputSchedule makeOutputSchedule(const SimParams &params, const Checkpoint &restart,
                                  bool restarting, double time) {
    OutputSchedule saved = restart.outputSchedule;
    if (restarting && !restart.hasOutputSchedule) {
        // Older checkpoints shared one clock and did not store its interval.
        saved.trajectory.interval = params.outputTime;
        saved.diagnostics = saved.checkpoint = saved.trajectory;
    }
    constexpr const char *failure = "output interval cannot advance simulation time";
    return {beginCadence(time, params.outputTime, saved.trajectory, failure),
            beginCadence(time, params.diagnosticsInterval(), saved.diagnostics, failure),
            beginCadence(time, params.checkpointInterval(), saved.checkpoint, failure)};
}

Cadence makeDipoleSchedule(const SimParams &params, const Checkpoint &restart, double time) {
    if (!params.dipoleRemoval || params.dipoleRemovalInterval == 0.0)
        return {};
    return beginCadence(time, params.dipoleRemovalInterval, restart.dipoleSchedule,
                        "dipole-removal interval cannot advance simulation time");
}

class SimulationRunner {
  public:
    SimulationRunner(SimParams params, std::string parameterFile, Checkpoint restart)
        : params_(std::move(params)), parameterFile_(std::move(parameterFile)),
          paths_(runPaths(params_)), restarting_(!params_.restartFile.empty()),
          vortices_(restarting_ ? std::move(restart.vortices) : makeInitialState(params_)),
          kernel_(makeBackendKernel(params_)),
          deviceStepper_(dynamic_cast<DeviceStepper *>(kernel_.get())),
          dipoles_(params_, restart.dipoleState), integrator_(0) {
        time_ = restarting_ ? restart.time : 0.0;
        if (time_ > params_.endTime)
            throw std::runtime_error("checkpoint time is later than endTime");
        timeStep_ = startingTimeStep(params_, restart, restarting_);
        outputSchedule_ = makeOutputSchedule(params_, restart, restarting_, time_);
        dipoleSchedule_ = makeDipoleSchedule(params_, restart, time_);
        acceptedSteps_ = restarting_ ? restart.acceptedSteps : 0;
        checkpointIndex_ = restarting_ ? restart.outputIndex : 0;
        eventIndex_ = restarting_ ? restart.eventIndex : 0;

        if (restarting_ && restart.outputIndex == std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("checkpoint index overflow");
        const std::size_t firstCheckpointIndex = restarting_ ? restart.outputIndex + 1 : 0;
        startingInvariants_ = computeInvariants(vortices_, *kernel_);
        initial_ = restarting_ ? restart.initialInvariants : startingInvariants_;
        if (!restarting_ && dipoles_.process(vortices_) != 0)
            startingInvariants_ = computeInvariants(vortices_, *kernel_);
        segmentReference_ = restarting_ && restart.hasSegmentInvariants ? restart.segmentInvariants
                                                                        : startingInvariants_;
        if (deviceStepper_)
            deviceStepper_->uploadState(vortices_);

        if (backendIsRoot())
            writers_.emplace(openRunWriters(paths_, params_, parameterFile_, outputSchedule_,
                                            firstCheckpointIndex));
    }

    void run() {
        writeInitialOutputs();
        while (time_ < params_.endTime)
            advanceOneStep();
    }

  private:
    void synchronizeHostState() {
        if (deviceStepper_ && !hostStateCurrent_) {
            deviceStepper_->downloadState(vortices_);
            hostStateCurrent_ = true;
        }
    }

    void writeTrajectory() {
        synchronizeHostState();
        if (deviceStepper_)
            deviceStepper_->evaluateState(velocity_);
        else
            kernel_->evaluate(vortices_, velocity_);
        if (backendIsRoot())
            writers_->trajectory.write(time_, eventIndex_, vortices_, velocity_);
    }

    void writeDiagnostics(const Invariants &current) {
        if (backendIsRoot()) {
            const auto sample =
                makeDiagnosticsSample(current, initial_, segmentReference_, dipoles_.counts());
            writers_->diagnostics.write(time_, eventIndex_, sample);
            printDiagnostics(time_, acceptedSteps_, params_.boundary, sample);
        }
    }

    void writeDiagnostics() {
        synchronizeHostState();
        writeDiagnostics(computeInvariants(vortices_, *kernel_));
    }

    void writeCheckpoint() {
        synchronizeHostState();
        if (!backendIsRoot())
            return;
        validateCheckpointDestination(paths_, checkpointIndex_, parameterFile_, params_);
        ::writeCheckpoint(paths_.checkpoints, vortices_, initial_, params_, segmentReference_,
                          dipoles_.state(), outputSchedule_,
                          {time_, timeStep_, acceptedSteps_, checkpointIndex_, eventIndex_,
                           dipoleSchedule_.nextTime});
    }

    void writeInitialOutputs() {
        writeTrajectory();
        writeDiagnostics(startingInvariants_);
        if (!restarting_)
            writeCheckpoint();
        if (backendIsRoot())
            writeRunProvenance(params_, parameterFile_, backendName(), backendRuntimeDetails(),
                               time_, eventIndex_, restarting_, vortices_.size(), timeStep_);
    }

    [[nodiscard]] double nextStepSize() const {
        const double timeToDipoleRemoval = dipoleSchedule_.interval > 0.0
                                               ? dipoleSchedule_.nextTime - time_
                                               : std::numeric_limits<double>::infinity();
        return std::min({timeStep_, params_.endTime - time_,
                         outputSchedule_.trajectory.nextTime - time_,
                         outputSchedule_.diagnostics.nextTime - time_,
                         outputSchedule_.checkpoint.nextTime - time_, timeToDipoleRemoval});
    }

    StepResult takeStep(double stepSize) {
        StepResult step{stepSize, timeStep_, 0.0, 0};
        if (deviceStepper_) {
            if (params_.integrator == IntegratorKind::rk4)
                deviceStepper_->rk4Step(stepSize);
            else
                step = deviceStepper_->dopri5Step(stepSize, params_.absoluteTolerance,
                                                  params_.relativeTolerance,
                                                  params_.minimumTimeStep, params_.maximumTimeStep);
            hostStateCurrent_ = false;
        } else if (params_.integrator == IntegratorKind::rk4) {
            integrator_.rk4Step(vortices_, stepSize, *kernel_);
        } else {
            step = integrator_.dopri5Step(vortices_, stepSize, *kernel_, params_);
        }
        return step;
    }

    void processDipoleEvent(double roundingSlack) {
        const bool removalDue =
            params_.dipoleRemoval &&
            (dipoleSchedule_.interval == 0.0 || time_ + roundingSlack >= dipoleSchedule_.nextTime);
        if (deviceStepper_ && removalDue)
            synchronizeHostState();
        if (removalDue && dipoles_.process(vortices_) != 0) {
            integrator_.invalidateCachedDerivative();
            if (deviceStepper_) {
                deviceStepper_->uploadState(vortices_);
                deviceStepper_->invalidateDerivative();
                hostStateCurrent_ = true;
            }
            segmentReference_ = computeInvariants(vortices_, *kernel_);
        }
        if (removalDue && dipoleSchedule_.interval > 0.0)
            advanceWhenDue(dipoleSchedule_, time_, roundingSlack);
    }

    void processOutputEvents(double roundingSlack, bool finalFrame) {
        const bool trajectoryDue = advanceWhenDue(outputSchedule_.trajectory, time_, roundingSlack);
        const bool diagnosticsDue =
            advanceWhenDue(outputSchedule_.diagnostics, time_, roundingSlack);
        const bool checkpointDue = advanceWhenDue(outputSchedule_.checkpoint, time_, roundingSlack);

        if (trajectoryDue || diagnosticsDue || checkpointDue || finalFrame) {
            if (eventIndex_ == std::numeric_limits<std::size_t>::max())
                throw std::runtime_error("output event-frame counter overflow");
            ++eventIndex_;
        }
        if (trajectoryDue || finalFrame)
            writeTrajectory();
        if (diagnosticsDue || finalFrame)
            writeDiagnostics();
        if (checkpointDue || finalFrame) {
            if (checkpointIndex_ == std::numeric_limits<std::size_t>::max())
                throw std::runtime_error("checkpoint index overflow");
            ++checkpointIndex_;
            writeCheckpoint();
        }
    }

    void advanceOneStep() {
        const double requestedStep = nextStepSize();
        if (!(time_ + requestedStep > time_))
            throw std::runtime_error("timestep cannot advance simulation time");
        const StepResult step = takeStep(requestedStep);
        timeStep_ = step.suggestedTimeStep;
        if (!std::isfinite(step.acceptedTimeStep) || !(time_ + step.acceptedTimeStep > time_)) {
            throw std::runtime_error("accepted timestep cannot advance simulation time");
        }
        time_ += step.acceptedTimeStep;
        if (acceptedSteps_ == std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("accepted-step counter overflow");
        ++acceptedSteps_;

        const double roundingSlack =
            16.0 * std::numeric_limits<double>::epsilon() * std::abs(time_);
        const bool finalFrame = time_ + roundingSlack >= params_.endTime;
        if (finalFrame)
            time_ = params_.endTime;
        processDipoleEvent(roundingSlack);
        processOutputEvents(roundingSlack, finalFrame);
    }

    SimParams params_;
    std::string parameterFile_;
    RunPaths paths_;
    bool restarting_;
    VortexSystem vortices_;
    std::unique_ptr<VelocityKernel> kernel_;
    DeviceStepper *deviceStepper_;
    Invariants initial_;
    Invariants startingInvariants_;
    DipoleManager dipoles_;
    Invariants segmentReference_;
    RungeKuttaIntegrator integrator_;
    VelocityField velocity_;
    bool hostStateCurrent_ = true;
    double time_ = 0.0;
    double timeStep_ = 0.0;
    OutputSchedule outputSchedule_;
    Cadence dipoleSchedule_;
    std::size_t acceptedSteps_ = 0;
    std::size_t checkpointIndex_ = 0;
    std::size_t eventIndex_ = 0;
    std::optional<RunWriters> writers_;
};

} // namespace

void runSimulation(SimParams params, const std::string &parameterFile) {
    Checkpoint restart = loadRestart(params);
    SimulationRunner(std::move(params), parameterFile, std::move(restart)).run();
}
