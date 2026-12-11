#ifndef POINT_VORTEX_BACKEND_CUDA_COMMON_CUH
#define POINT_VORTEX_BACKEND_CUDA_COMMON_CUH

#include "backend.h"
#include "timestep.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cuda_runtime.h>
#include <limits>
#include <math_constants.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cuda_detail {

inline void cudaCheck(cudaError_t status, const char *operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template <typename T> class CudaBuffer {
  public:
    CudaBuffer() = default;
    ~CudaBuffer() { reset(); }
    CudaBuffer(const CudaBuffer &) = delete;
    CudaBuffer &operator=(const CudaBuffer &) = delete;
    CudaBuffer(CudaBuffer &&other) noexcept : data_(std::exchange(other.data_, nullptr)) {}
    CudaBuffer &operator=(CudaBuffer &&other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, nullptr);
        }
        return *this;
    }

    void allocate(std::size_t count, const char *operation) {
        reset();
        cudaCheck(cudaMalloc(reinterpret_cast<void **>(&data_), count * sizeof(T)), operation);
    }
    void reset() noexcept {
        cudaFree(data_);
        data_ = nullptr;
    }
    [[nodiscard]] T *get() const noexcept { return data_; }

  private:
    T *data_ = nullptr;
};

__global__ static void validateStateKernel(const double *x, const double *y, std::size_t count,
                                           BoundaryKind boundary, double diskRadiusSquared,
                                           int *failure) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const double px = x[index], py = y[index];
    if (!isfinite(px) || !isfinite(py))
        atomicOr(failure, 1);
    else if (boundary == BoundaryKind::disk && px * px + py * py >= diskRadiusSquared)
        atomicOr(failure, 2);
}

__global__ static void makeStageKernel(double *x, double *y, const double *initialX,
                                       const double *initialY, const double *const *stageX,
                                       const double *const *stageY, std::size_t count, double dt,
                                       double c0, double c1, double c2, double c3, double c4,
                                       double c5, double c6) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const double coefficients[7] = {c0, c1, c2, c3, c4, c5, c6};
    double dx = 0.0, dy = 0.0;
    for (int stage = 0; stage < 7; ++stage) {
        if (coefficients[stage] != 0.0) {
            dx += coefficients[stage] * stageX[stage][index];
            dy += coefficients[stage] * stageY[stage][index];
        }
    }
    x[index] = initialX[index] + dt * dx;
    y[index] = initialY[index] + dt * dy;
}

__global__ static void rk4CombineKernel(double *x, double *y, const double *initialX,
                                        const double *initialY, const double *const *stageX,
                                        const double *const *stageY, std::size_t count, double dt) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    x[index] = initialX[index] + dt *
                                     (stageX[0][index] + 2.0 * stageX[1][index] +
                                      2.0 * stageX[2][index] + stageX[3][index]) /
                                     6.0;
    y[index] = initialY[index] + dt *
                                     (stageY[0][index] + 2.0 * stageY[1][index] +
                                      2.0 * stageY[2][index] + stageY[3][index]) /
                                     6.0;
}

__global__ static void dopriErrorKernel(const double *initialX, const double *initialY,
                                        const double *candidateX, const double *candidateY,
                                        const double *const *stageX, const double *const *stageY,
                                        std::size_t count, double dt, double absoluteTolerance,
                                        double relativeTolerance, double *blockErrors) {
    __shared__ double maximum[256];
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double local = 0.0;
    if (index < count) {
        constexpr auto weights = integrator_detail::dopriErrorWeights;
        double errorX = 0.0, errorY = 0.0;
        for (int stage = 0; stage < 7; ++stage) {
            errorX += dt * weights.values[stage] * stageX[stage][index];
            errorY += dt * weights.values[stage] * stageY[stage][index];
        }
        const double scaleX = absoluteTolerance + relativeTolerance * fmax(fabs(initialX[index]),
                                                                           fabs(candidateX[index]));
        const double scaleY = absoluteTolerance + relativeTolerance * fmax(fabs(initialY[index]),
                                                                           fabs(candidateY[index]));
        if (!isfinite(errorX) || !isfinite(errorY) || !isfinite(scaleX) || !isfinite(scaleY) ||
            !(scaleX > 0.0) || !(scaleY > 0.0))
            local = CUDART_INF;
        else
            local = fmax(fabs(errorX) / scaleX, fabs(errorY) / scaleY);
    }
    maximum[threadIdx.x] = local;
    __syncthreads();
    for (unsigned offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset)
            maximum[threadIdx.x] = fmax(maximum[threadIdx.x], maximum[threadIdx.x + offset]);
        __syncthreads();
    }
    if (threadIdx.x == 0)
        blockErrors[blockIdx.x] = maximum[0];
}

template <class Interaction> class CudaKernel final : public VelocityKernel, public DeviceStepper {
  public:
    explicit CudaKernel(const SimParams &params)
        : interaction_(params), boundary_(params.boundary),
          diskRadiusSquared_(params.diskRadius * params.diskRadius),
          cpu_(makeReferenceKernel(params)) {}

    void evaluateRange(const std::vector<double> &x, const std::vector<double> &y,
                       const std::vector<double> &gamma, VelocityField &velocity, std::size_t begin,
                       std::size_t end) const override {
        validateVortexArrays(x, y, gamma);
        const std::size_t count = x.size();
        if (begin > end || end > count)
            throw std::invalid_argument("invalid CUDA vortex arrays or target range");
        validateGeometry(x, y, gamma);

        velocity.resize(count);
        if (begin == end)
            return;
        upload(x, y, gamma);
        evaluateDevice(deviceX_.get(), deviceY_.get(), deviceU_.get(), deviceV_.get(), begin, end);
        cudaCheck(cudaMemcpy(velocity.x.data() + begin, deviceU_.get() + begin,
                             (end - begin) * sizeof(double), cudaMemcpyDeviceToHost),
                  "copy u from GPU");
        cudaCheck(cudaMemcpy(velocity.y.data() + begin, deviceV_.get() + begin,
                             (end - begin) * sizeof(double), cudaMemcpyDeviceToHost),
                  "copy v from GPU");
    }

    double hamiltonian(const VortexSystem &state) const override {
        return cpu_->hamiltonian(state);
    }
    void uploadState(const VortexSystem &state) const override {
        state.validate();
        validateGeometry(state.x, state.y, state.circulation);
        upload(state.x, state.y, state.circulation);
    }
    void downloadState(VortexSystem &state) const override {
        requireDeviceState();
        if (state.size() != stateCount_)
            throw std::runtime_error("host and CUDA vortex populations differ");
        if (stateCount_ == 0)
            return;
        const std::size_t bytes = stateCount_ * sizeof(double);
        cudaCheck(cudaMemcpy(state.x.data(), deviceX_.get(), bytes, cudaMemcpyDeviceToHost),
                  "download state x from GPU");
        cudaCheck(cudaMemcpy(state.y.data(), deviceY_.get(), bytes, cudaMemcpyDeviceToHost),
                  "download state y from GPU");
        state.validate();
    }
    void evaluateState(VelocityField &velocity) const override {
        requireDeviceState();
        velocity.resize(stateCount_);
        if (stateCount_ == 0)
            return;
        evaluateDevice(deviceX_.get(), deviceY_.get(), deviceU_.get(), deviceV_.get(), 0,
                       stateCount_);
        const std::size_t bytes = stateCount_ * sizeof(double);
        cudaCheck(cudaMemcpy(velocity.x.data(), deviceU_.get(), bytes, cudaMemcpyDeviceToHost),
                  "download velocity x from GPU");
        cudaCheck(cudaMemcpy(velocity.y.data(), deviceV_.get(), bytes, cudaMemcpyDeviceToHost),
                  "download velocity y from GPU");
        for (std::size_t i = 0; i < stateCount_; ++i)
            if (!std::isfinite(velocity.x[i]) || !std::isfinite(velocity.y[i]))
                throw std::runtime_error(
                    "non-finite CUDA velocity; check scales and close encounters");
    }
    void rk4Step(double dt) const override {
        if (!std::isfinite(dt) || !(dt > 0.0))
            throw std::invalid_argument("timestep must be finite and positive");
        requireDeviceState();
        if (stateCount_ == 0)
            return;
        copyStateToInitial();
        fsalValid_ = false;
        evaluateDevice(deviceX_.get(), deviceY_.get(), deviceStageX_[0].get(),
                       deviceStageY_[0].get(), 0, stateCount_);
        makeStage(0.5 * dt, {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
        evaluateDevice(deviceTemporaryX_.get(), deviceTemporaryY_.get(), deviceStageX_[1].get(),
                       deviceStageY_[1].get(), 0, stateCount_);
        makeStage(0.5 * dt, {0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
        evaluateDevice(deviceTemporaryX_.get(), deviceTemporaryY_.get(), deviceStageX_[2].get(),
                       deviceStageY_[2].get(), 0, stateCount_);
        makeStage(dt, {0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0});
        evaluateDevice(deviceTemporaryX_.get(), deviceTemporaryY_.get(), deviceStageX_[3].get(),
                       deviceStageY_[3].get(), 0, stateCount_);
        const int blocks = blockCount(stateCount_);
        rk4CombineKernel<<<blocks, threadsPerBlock>>>(
            deviceTemporaryX_.get(), deviceTemporaryY_.get(), deviceInitialX_.get(),
            deviceInitialY_.get(), deviceStageXPtrs_.get(), deviceStageYPtrs_.get(), stateCount_,
            dt);
        cudaCheck(cudaGetLastError(), "launch CUDA RK4 final stage");
        validateDeviceState(deviceTemporaryX_.get(), deviceTemporaryY_.get());
        std::swap(deviceX_, deviceTemporaryX_);
        std::swap(deviceY_, deviceTemporaryY_);
    }
    StepResult dopri5Step(double dt, double absoluteTolerance, double relativeTolerance,
                          double minimumTimeStep, double maximumTimeStep) const override {
        if (!std::isfinite(dt) || !(dt > 0.0))
            throw std::invalid_argument("timestep must be finite and positive");
        requireDeviceState();
        integrator_detail::DopriStepSize stepSize(minimumTimeStep, maximumTimeStep);
        if (stateCount_ == 0)
            return {dt, stepSize.suggest(dt, 0.0), 0.0, 0};
        copyStateToInitial();
        if (!fsalValid_)
            evaluateDevice(deviceX_.get(), deviceY_.get(), deviceStageX_[0].get(),
                           deviceStageY_[0].get(), 0, stateCount_);
        for (;;) {
            try {
                makeDopriStages(dt);
            } catch (const TrialDomainError &) {
                dt = stepSize.retry(
                    dt, dt * 0.2,
                    "adaptive CUDA integrator could not keep trial stages inside the domain");
                continue;
            }
            const double error = dopriError(dt, absoluteTolerance, relativeTolerance);
            const double suggested = stepSize.suggest(dt, error);
            if (error <= 1.0) {
                const std::size_t bytes = stateCount_ * sizeof(double);
                cudaCheck(cudaMemcpy(deviceX_.get(), deviceTemporaryX_.get(), bytes,
                                     cudaMemcpyDeviceToDevice),
                          "accept CUDA DOPRI5 x state");
                cudaCheck(cudaMemcpy(deviceY_.get(), deviceTemporaryY_.get(), bytes,
                                     cudaMemcpyDeviceToDevice),
                          "accept CUDA DOPRI5 y state");
                std::swap(deviceStageX_[0], deviceStageX_[6]);
                std::swap(deviceStageY_[0], deviceStageY_[6]);
                refreshStagePointers();
                fsalValid_ = true;
                return {dt, suggested, error, stepSize.rejected()};
            }
            dt = stepSize.retry(dt, std::min(suggested, dt * 0.9),
                                "adaptive CUDA integrator could not satisfy tolerance");
        }
    }
    void invalidateDerivative() const noexcept override { fsalValid_ = false; }

  private:
    static constexpr int threadsPerBlock = 256;
    int blockCount(std::size_t count) const {
        const std::size_t blocks = (count + threadsPerBlock - 1) / threadsPerBlock;
        if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("CUDA grid exceeds the supported block count");
        return static_cast<int>(blocks);
    }
    void upload(const std::vector<double> &x, const std::vector<double> &y,
                const std::vector<double> &gamma) const {
        ensureCapacity(x.size());
        deviceStateValid_ = false;
        fsalValid_ = false;
        if (!x.empty()) {
            const std::size_t bytes = x.size() * sizeof(double);
            cudaCheck(cudaMemcpy(deviceX_.get(), x.data(), bytes, cudaMemcpyHostToDevice),
                      "upload state x to GPU");
            cudaCheck(cudaMemcpy(deviceY_.get(), y.data(), bytes, cudaMemcpyHostToDevice),
                      "upload state y to GPU");
            interaction_.uploadCirculation(gamma, deviceGamma_.get());
        }
        stateCount_ = x.size();
        deviceStateValid_ = true;
    }
    void validateGeometry(const std::vector<double> &x, const std::vector<double> &y,
                          const std::vector<double> &circulation) const {
        if (isPeriodicY(boundary_))
            validatePeriodicCirculation(circulation);
        cpu_->validatePositions(x, y);
    }
    void requireDeviceState() const {
        if (!deviceStateValid_)
            throw std::logic_error("CUDA device state has not been uploaded");
    }
    void refreshStagePointers() const {
        std::array<double *, 7> stageXPointers{}, stageYPointers{};
        for (std::size_t stage = 0; stage < deviceStageX_.size(); ++stage) {
            stageXPointers[stage] = deviceStageX_[stage].get();
            stageYPointers[stage] = deviceStageY_[stage].get();
        }
        cudaCheck(cudaMemcpy(deviceStageXPtrs_.get(), stageXPointers.data(),
                             stageXPointers.size() * sizeof(double *), cudaMemcpyHostToDevice),
                  "upload CUDA x-stage pointers");
        cudaCheck(cudaMemcpy(deviceStageYPtrs_.get(), stageYPointers.data(),
                             stageYPointers.size() * sizeof(double *), cudaMemcpyHostToDevice),
                  "upload CUDA y-stage pointers");
    }
    void checkFailure(const char *operation) const {
        int failure = 0;
        cudaCheck(cudaMemcpy(&failure, deviceFailure_.get(), sizeof(int), cudaMemcpyDeviceToHost),
                  "read CUDA state-validation flag");
        if (failure == 2)
            throw TrialDomainError("trial vortex stage lies on or outside the disk");
        if (failure)
            throw std::runtime_error(std::string(operation) +
                                     ": non-finite, coincident, or out-of-domain vortex state");
    }
    void validateDeviceState(const double *x, const double *y) const {
        cudaCheck(cudaMemset(deviceFailure_.get(), 0, sizeof(int)),
                  "clear CUDA state-validation flag");
        validateStateKernel<<<blockCount(stateCount_), threadsPerBlock>>>(
            x, y, stateCount_, boundary_, diskRadiusSquared_, deviceFailure_.get());
        cudaCheck(cudaGetLastError(), "launch CUDA state-validation kernel");
        checkFailure("CUDA state validation failed");
    }
    void evaluateDevice(const double *x, const double *y, double *u, double *v, std::size_t begin,
                        std::size_t end) const {
        if (begin == end)
            return;
        cudaCheck(cudaMemset(deviceFailure_.get(), 0, sizeof(int)),
                  "clear CUDA velocity error flag");
        interaction_.launch(blockCount(end - begin), threadsPerBlock, x, y, deviceGamma_.get(), u,
                            v, stateCount_, begin, end, deviceFailure_.get());
        cudaCheck(cudaGetLastError(), "launch CUDA velocity kernel");
        checkFailure("CUDA velocity evaluation failed");
    }
    void copyStateToInitial() const {
        const std::size_t bytes = stateCount_ * sizeof(double);
        cudaCheck(
            cudaMemcpy(deviceInitialX_.get(), deviceX_.get(), bytes, cudaMemcpyDeviceToDevice),
            "copy CUDA initial x state");
        cudaCheck(
            cudaMemcpy(deviceInitialY_.get(), deviceY_.get(), bytes, cudaMemcpyDeviceToDevice),
            "copy CUDA initial y state");
    }
    void makeStage(double dt, const std::array<double, 7> &coefficients) const {
        makeStageKernel<<<blockCount(stateCount_), threadsPerBlock>>>(
            deviceTemporaryX_.get(), deviceTemporaryY_.get(), deviceInitialX_.get(),
            deviceInitialY_.get(), deviceStageXPtrs_.get(), deviceStageYPtrs_.get(), stateCount_,
            dt, coefficients[0], coefficients[1], coefficients[2], coefficients[3], coefficients[4],
            coefficients[5], coefficients[6]);
        cudaCheck(cudaGetLastError(), "launch CUDA Runge--Kutta stage");
    }
    void makeDopriStages(double dt) const {
        for (std::size_t stage = 1; stage < 7; ++stage) {
            makeStage(dt, integrator_detail::dopriCoefficients[stage]);
            evaluateDevice(deviceTemporaryX_.get(), deviceTemporaryY_.get(),
                           deviceStageX_[stage].get(), deviceStageY_[stage].get(), 0, stateCount_);
        }
    }
    double dopriError(double dt, double absoluteTolerance, double relativeTolerance) const {
        const int blocks = blockCount(stateCount_);
        dopriErrorKernel<<<blocks, threadsPerBlock>>>(
            deviceInitialX_.get(), deviceInitialY_.get(), deviceTemporaryX_.get(),
            deviceTemporaryY_.get(), deviceStageXPtrs_.get(), deviceStageYPtrs_.get(), stateCount_,
            dt, absoluteTolerance, relativeTolerance, deviceBlockErrors_.get());
        cudaCheck(cudaGetLastError(), "launch CUDA DOPRI5 error kernel");
        hostBlockErrors_.resize(static_cast<std::size_t>(blocks));
        cudaCheck(cudaMemcpy(hostBlockErrors_.data(), deviceBlockErrors_.get(),
                             hostBlockErrors_.size() * sizeof(double), cudaMemcpyDeviceToHost),
                  "download CUDA DOPRI5 error blocks");
        return *std::max_element(hostBlockErrors_.begin(), hostBlockErrors_.end());
    }
    void ensureCapacity(std::size_t count) const {
        if (count <= capacity_)
            return;
        release();
        try {
            deviceX_.allocate(count, "cudaMalloc(x)");
            deviceY_.allocate(count, "cudaMalloc(y)");
            deviceGamma_.allocate(count, "cudaMalloc(circulation)");
            deviceU_.allocate(count, "cudaMalloc(u)");
            deviceV_.allocate(count, "cudaMalloc(v)");
            deviceInitialX_.allocate(count, "cudaMalloc(initial x)");
            deviceInitialY_.allocate(count, "cudaMalloc(initial y)");
            deviceTemporaryX_.allocate(count, "cudaMalloc(temporary x)");
            deviceTemporaryY_.allocate(count, "cudaMalloc(temporary y)");
            for (std::size_t stage = 0; stage < deviceStageX_.size(); ++stage) {
                deviceStageX_[stage].allocate(count, "cudaMalloc(x stage)");
                deviceStageY_[stage].allocate(count, "cudaMalloc(y stage)");
            }
            deviceStageXPtrs_.allocate(deviceStageX_.size(), "cudaMalloc(x-stage pointers)");
            deviceStageYPtrs_.allocate(deviceStageY_.size(), "cudaMalloc(y-stage pointers)");
            deviceBlockErrors_.allocate((count + threadsPerBlock - 1) / threadsPerBlock,
                                        "cudaMalloc(DOPRI5 errors)");
            deviceFailure_.allocate(1, "cudaMalloc(error flag)");
            refreshStagePointers();
            capacity_ = count;
        } catch (...) {
            release();
            throw;
        }
    }
    void release() const noexcept {
        deviceX_.reset();
        deviceY_.reset();
        deviceGamma_.reset();
        deviceU_.reset();
        deviceV_.reset();
        deviceInitialX_.reset();
        deviceInitialY_.reset();
        deviceTemporaryX_.reset();
        deviceTemporaryY_.reset();
        for (auto &stage : deviceStageX_)
            stage.reset();
        for (auto &stage : deviceStageY_)
            stage.reset();
        deviceStageXPtrs_.reset();
        deviceStageYPtrs_.reset();
        deviceBlockErrors_.reset();
        deviceFailure_.reset();
        capacity_ = 0;
        stateCount_ = 0;
        deviceStateValid_ = false;
        fsalValid_ = false;
    }
    Interaction interaction_;
    BoundaryKind boundary_;
    double diskRadiusSquared_;
    std::unique_ptr<VelocityKernel> cpu_;
    mutable CudaBuffer<double> deviceX_, deviceY_;
    mutable CudaBuffer<typename Interaction::Circulation> deviceGamma_;
    mutable CudaBuffer<double> deviceU_, deviceV_;
    mutable CudaBuffer<double> deviceInitialX_, deviceInitialY_;
    mutable CudaBuffer<double> deviceTemporaryX_, deviceTemporaryY_;
    mutable std::array<CudaBuffer<double>, 7> deviceStageX_;
    mutable std::array<CudaBuffer<double>, 7> deviceStageY_;
    mutable CudaBuffer<double *> deviceStageXPtrs_, deviceStageYPtrs_;
    mutable CudaBuffer<double> deviceBlockErrors_;
    mutable CudaBuffer<int> deviceFailure_;
    mutable std::vector<double> hostBlockErrors_;
    mutable std::size_t capacity_ = 0;
    mutable std::size_t stateCount_ = 0;
    mutable bool deviceStateValid_ = false;
    mutable bool fsalValid_ = false;
};

inline std::string runtimeDetails() {
    int device = 0;
    cudaCheck(cudaGetDevice(&device), "query CUDA device");
    cudaDeviceProp properties{};
    cudaCheck(cudaGetDeviceProperties(&properties, device), "query CUDA device properties");
    return "cuda_device " + std::to_string(device) + "\ncuda_device_name \"" +
           std::string(properties.name) + "\"\ncuda_compute_capability " +
           std::to_string(properties.major) + "." + std::to_string(properties.minor);
}

} // namespace cuda_detail

#endif
