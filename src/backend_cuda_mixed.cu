#include "backend_cuda_common.cuh"

namespace {

using cuda_detail::cudaCheck;

struct DeviceGeometry {
    BoundaryKind boundary;
    float coreRadiusSquared;
    double boxLengthX;
    double boxLengthY;
    double diskRadius;
    float waveNumber;
    float periodicScale;
    float inverseRadius;
    int periodicImageLayers;
};

__device__ inline void setFailure(int *failure) { atomicOr(failure, 1); }

template <BoundaryKind boundary>
__device__ __forceinline__ void accumulateInteraction(
    const double *x, const double *y, const float *gamma, std::size_t target,
    std::size_t source, double targetX, double targetY, float normalizedTargetX,
    float normalizedTargetY, DeviceGeometry geometry, float &velocityX, float &velocityY,
    int *failure) {
    constexpr float inverseTwoPi = 0.15915494309189533577F;
    const float sourceGamma = gamma[source];

    if constexpr (boundary == BoundaryKind::infinite) {
        if (source == target)
            return;
        const float dx = static_cast<float>(targetX - x[source]);
        const float dy = static_cast<float>(targetY - y[source]);
        const float denominator = dx * dx + dy * dy + geometry.coreRadiusSquared;
        if (denominator == 0.0F || !isfinite(denominator)) {
            setFailure(failure);
            return;
        }
        const float coefficient = inverseTwoPi * sourceGamma / denominator;
        velocityX -= coefficient * dy;
        velocityY += coefficient * dx;
    } else if constexpr (boundary == BoundaryKind::periodic_x) {
        if (source == target)
            return;
        const float scaledX = static_cast<float>(
            static_cast<double>(geometry.waveNumber) *
            remainder(targetX - x[source], geometry.boxLengthX));
        const float scaledY = static_cast<float>(
            static_cast<double>(geometry.waveNumber) * (targetY - y[source]));
        float sinhRatio = 0.0F, sineRatio = 0.0F;
        if (fabsf(scaledY) <= 40.0F) {
            const float sinhHalfY = sinhf(0.5F * scaledY);
            const float sinHalfX = sinf(0.5F * scaledX);
            const float denominator =
                2.0F * (sinhHalfY * sinhHalfY + sinHalfX * sinHalfX);
            if (denominator == 0.0F || !isfinite(denominator)) {
                setFailure(failure);
                return;
            }
            sinhRatio = sinhf(scaledY) / denominator;
            sineRatio = sinf(scaledX) / denominator;
        } else {
            const float q = expf(-fabsf(scaledY));
            const float denominator = 1.0F + q * q - 2.0F * q * cosf(scaledX);
            sinhRatio = copysignf((1.0F - q * q) / denominator, scaledY);
            sineRatio = 2.0F * q * sinf(scaledX) / denominator;
        }
        velocityX -= geometry.periodicScale * sourceGamma * sinhRatio;
        velocityY += geometry.periodicScale * sourceGamma * sineRatio;
    } else if constexpr (boundary == BoundaryKind::periodic) {
        if (source == target)
            return;
        constexpr float twoPi = 6.28318530717958647693F;
        const float dx = static_cast<float>(
            static_cast<double>(geometry.waveNumber) *
            remainder(targetX - x[source], geometry.boxLengthX));
        const float dy = static_cast<float>(
            static_cast<double>(geometry.waveNumber) *
            remainder(targetY - y[source], geometry.boxLengthY));
        const float sineX = sinf(dx), sineY = sinf(dy);
        const float sinHalfX = sinf(0.5F * dx), sinHalfY = sinf(0.5F * dy);
        for (int image = -geometry.periodicImageLayers;
             image <= geometry.periodicImageLayers; ++image) {
            const float shiftedX = dx - twoPi * static_cast<float>(image);
            const float shiftedY = dy - twoPi * static_cast<float>(image);
            const float sinhHalfX =
                fabsf(shiftedX) > 40.0F ? CUDART_INF_F : sinhf(0.5F * shiftedX);
            const float sinhHalfY =
                fabsf(shiftedY) > 40.0F ? CUDART_INF_F : sinhf(0.5F * shiftedY);
            const float denominatorU =
                2.0F * (sinhHalfX * sinhHalfX + sinHalfY * sinHalfY);
            const float denominatorV =
                2.0F * (sinhHalfY * sinhHalfY + sinHalfX * sinHalfX);
            if (denominatorU == 0.0F || denominatorV == 0.0F) {
                setFailure(failure);
                continue;
            }
            velocityX -= geometry.periodicScale * sourceGamma * sineY / denominatorU;
            velocityY += geometry.periodicScale * sourceGamma * sineX / denominatorV;
        }
    } else {
        if (source != target) {
            const float dx = static_cast<float>(targetX - x[source]);
            const float dy = static_cast<float>(targetY - y[source]);
            const float denominator = dx * dx + dy * dy;
            if (denominator == 0.0F || !isfinite(denominator)) {
                setFailure(failure);
            } else {
                const float coefficient = inverseTwoPi * sourceGamma / denominator;
                velocityX -= coefficient * dy;
                velocityY += coefficient * dx;
            }
        }
        const float sourceX = static_cast<float>(
            x[source] * static_cast<double>(geometry.inverseRadius));
        const float sourceY = static_cast<float>(
            y[source] * static_cast<double>(geometry.inverseRadius));
        const float a =
            1.0F - (normalizedTargetX * sourceX + normalizedTargetY * sourceY);
        const float b = normalizedTargetY * sourceX - normalizedTargetX * sourceY;
        const float denominator = a * a + b * b;
        if (denominator == 0.0F || !isfinite(denominator)) {
            setFailure(failure);
            return;
        }
        const float imageX = -a * sourceX - b * sourceY;
        const float imageY = -a * sourceY + b * sourceX;
        const float coefficient =
            -inverseTwoPi * sourceGamma * geometry.inverseRadius / denominator;
        velocityX -= coefficient * imageY;
        velocityY += coefficient * imageX;
    }
}

template <BoundaryKind boundary>
__global__ void velocityKernel(const double *x, const double *y, const float *gamma, double *u,
                               double *v, std::size_t count, std::size_t begin, std::size_t end,
                               DeviceGeometry geometry, int *failure) {
    const std::size_t target =
        begin + static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (target >= end)
        return;
    const double targetX = x[target], targetY = y[target];
    if (!isfinite(targetX) || !isfinite(targetY)) {
        setFailure(failure);
        return;
    }
    if (boundary == BoundaryKind::disk &&
        targetX * targetX + targetY * targetY >= geometry.diskRadius * geometry.diskRadius) {
        atomicOr(failure, 2);
        return;
    }

    const float normalizedTargetX = static_cast<float>(
        targetX * static_cast<double>(geometry.inverseRadius));
    const float normalizedTargetY = static_cast<float>(
        targetY * static_cast<double>(geometry.inverseRadius));
    float ux0 = 0.0F, ux1 = 0.0F, ux2 = 0.0F, ux3 = 0.0F;
    float uy0 = 0.0F, uy1 = 0.0F, uy2 = 0.0F, uy3 = 0.0F;
    std::size_t source = 0;
    for (; source + 3 < count; source += 4) {
        accumulateInteraction<boundary>(x, y, gamma, target, source, targetX, targetY,
                                        normalizedTargetX, normalizedTargetY, geometry, ux0, uy0,
                                        failure);
        accumulateInteraction<boundary>(x, y, gamma, target, source + 1, targetX, targetY,
                                        normalizedTargetX, normalizedTargetY, geometry, ux1, uy1,
                                        failure);
        accumulateInteraction<boundary>(x, y, gamma, target, source + 2, targetX, targetY,
                                        normalizedTargetX, normalizedTargetY, geometry, ux2, uy2,
                                        failure);
        accumulateInteraction<boundary>(x, y, gamma, target, source + 3, targetX, targetY,
                                        normalizedTargetX, normalizedTargetY, geometry, ux3, uy3,
                                        failure);
    }
    for (; source < count; ++source)
        accumulateInteraction<boundary>(x, y, gamma, target, source, targetX, targetY,
                                        normalizedTargetX, normalizedTargetY, geometry, ux0, uy0,
                                        failure);
    const float velocityX = (ux0 + ux1) + (ux2 + ux3);
    const float velocityY = (uy0 + uy1) + (uy2 + uy3);
    if (!isfinite(velocityX) || !isfinite(velocityY))
        setFailure(failure);
    else {
        u[target] = static_cast<double>(velocityX);
        v[target] = static_cast<double>(velocityY);
    }
}

class MixedInteractions {
  public:
    using Circulation = float;

    explicit MixedInteractions(const SimParams &params) {
        geometry_.boundary = params.boundary;
        geometry_.coreRadiusSquared = narrowFloat(params.coreRadius * params.coreRadius,
                                                   "core-radius squared", true);
        geometry_.boxLengthX = params.boxLengthX;
        geometry_.boxLengthY = params.boxLengthY;
        geometry_.diskRadius = params.diskRadius;
        geometry_.periodicImageLayers = params.periodicImageLayers;
        if (params.boundary == BoundaryKind::periodic_x ||
            params.boundary == BoundaryKind::periodic) {
            geometry_.waveNumber =
                narrowFloat(2.0 * CUDART_PI / params.boxLengthX, "periodic wave number", false);
            geometry_.periodicScale =
                narrowFloat(0.5 / params.boxLengthX, "periodic velocity scale", false);
        }
        if (params.boundary == BoundaryKind::disk)
            geometry_.inverseRadius =
                narrowFloat(1.0 / params.diskRadius, "inverse disk radius", false);
    }

    void uploadCirculation(const std::vector<double> &gamma, float *device) const {
        hostGammaFloat_.resize(gamma.size());
        for (std::size_t index = 0; index < gamma.size(); ++index) {
            hostGammaFloat_[index] = static_cast<float>(gamma[index]);
            if (!std::isfinite(hostGammaFloat_[index]) ||
                (gamma[index] != 0.0 && hostGammaFloat_[index] == 0.0F))
                throw std::invalid_argument(
                    "CUDA mixed backend cannot represent circulation in FP32");
        }
        cudaCheck(cudaMemcpy(device, hostGammaFloat_.data(), gamma.size() * sizeof(float),
                             cudaMemcpyHostToDevice),
                  "upload mixed circulation to GPU");
    }

    void launch(int blocks, int threads, const double *x, const double *y, const float *gamma,
                double *u, double *v, std::size_t count, std::size_t begin, std::size_t end,
                int *failure) const {
        switch (geometry_.boundary) {
        case BoundaryKind::infinite:
            launchVelocity<BoundaryKind::infinite>(blocks, threads, x, y, gamma, u, v, count, begin,
                                                   end, failure);
            break;
        case BoundaryKind::periodic_x:
            launchVelocity<BoundaryKind::periodic_x>(blocks, threads, x, y, gamma, u, v, count,
                                                     begin, end, failure);
            break;
        case BoundaryKind::periodic:
            launchVelocity<BoundaryKind::periodic>(blocks, threads, x, y, gamma, u, v, count, begin,
                                                   end, failure);
            break;
        case BoundaryKind::disk:
            launchVelocity<BoundaryKind::disk>(blocks, threads, x, y, gamma, u, v, count, begin,
                                               end, failure);
            break;
        }
    }

  private:
    template <BoundaryKind boundary>
    void launchVelocity(int blocks, int threads, const double *x, const double *y,
                        const float *gamma, double *u, double *v, std::size_t count,
                        std::size_t begin, std::size_t end, int *failure) const {
        velocityKernel<boundary>
            <<<blocks, threads>>>(x, y, gamma, u, v, count, begin, end, geometry_, failure);
    }

    static float narrowFloat(double value, const char *quantity, bool allowZero) {
        const float result = static_cast<float>(value);
        if (!std::isfinite(value) || !std::isfinite(result) ||
            (allowZero ? result < 0.0F : result <= 0.0F) || (value > 0.0 && result == 0.0F))
            throw std::invalid_argument(std::string("CUDA mixed backend cannot represent ") +
                                        quantity + " in FP32");
        return result;
    }

    DeviceGeometry geometry_{};
    mutable std::vector<float> hostGammaFloat_;
};

} // namespace

void backendInitialize(int &, char **&) { cudaCheck(cudaFree(nullptr), "initialize CUDA mixed"); }
void backendFinalize() {}
void backendAbort(int) {}
bool backendIsRoot() { return true; }
const char *backendName() { return "CUDA-mixed-FP32/FP64"; }
std::string backendRuntimeDetails() {
    return cuda_detail::runtimeDetails() +
           "\ncuda_precision mixed\ncuda_interactions fp32\ncuda_state fp64" +
           "\ncuda_integrators rk4,dopri5" + "\ncuda_boundaries infinite,periodic_x,periodic,disk";
}
std::unique_ptr<VelocityKernel> makeBackendKernel(const SimParams &params) {
    return std::make_unique<cuda_detail::CudaKernel<MixedInteractions>>(params);
}
