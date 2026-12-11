#include "backend_cuda_common.cuh"

namespace {

using cuda_detail::cudaCheck;

struct DeviceGeometry {
    BoundaryKind boundary;
    double coreRadiusSquared;
    double boxLengthX;
    double boxLengthY;
    double diskRadius;
    int periodicImageLayers;
};

__global__ void velocityKernel(const double *x, const double *y, const double *gamma, double *u,
                               double *v, std::size_t count, std::size_t begin, std::size_t end,
                               DeviceGeometry geometry, int *failure) {
    const std::size_t target =
        begin + static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (target >= end)
        return;
    if (!isfinite(x[target]) || !isfinite(y[target])) {
        atomicOr(failure, 1);
        return;
    }
    if (geometry.boundary == BoundaryKind::disk && x[target] * x[target] + y[target] * y[target] >=
                                                       geometry.diskRadius * geometry.diskRadius) {
        atomicOr(failure, 2);
        return;
    }
    constexpr double inverseTwoPi = 0.15915494309189533576888376337251;
    constexpr double twoPi = 6.283185307179586476925286766559;
    double velocityX = 0.0, velocityY = 0.0;
    double inverseRadius = 0.0, targetX = 0.0, targetY = 0.0;
    double waveNumber = 0.0, periodicScale = 0.0;
    if (geometry.boundary == BoundaryKind::periodic_x ||
        geometry.boundary == BoundaryKind::periodic) {
        waveNumber = twoPi / geometry.boxLengthX;
        periodicScale = 0.5 / geometry.boxLengthX;
    }
    if (geometry.boundary == BoundaryKind::disk) {
        inverseRadius = 1.0 / geometry.diskRadius;
        targetX = x[target] * inverseRadius;
        targetY = y[target] * inverseRadius;
    }

    for (std::size_t source = 0; source < count; ++source) {
        if (geometry.boundary == BoundaryKind::infinite) {
            if (source == target)
                continue;
            const double dx = x[target] - x[source];
            const double dy = y[target] - y[source];
            const double denominator = dx * dx + dy * dy + geometry.coreRadiusSquared;
            if (denominator == 0.0) {
                atomicOr(failure, 1);
                continue;
            }
            const double coefficient = inverseTwoPi * gamma[source] / denominator;
            velocityX -= coefficient * dy;
            velocityY += coefficient * dx;
        } else if (geometry.boundary == BoundaryKind::periodic_x) {
            if (source == target)
                continue;
            const double scaledX =
                waveNumber * remainder(x[target] - x[source], geometry.boxLengthX);
            const double scaledY = waveNumber * (y[target] - y[source]);
            const double magnitudeY = fabs(scaledY);
            double sinhRatio = 0.0, sineRatio = 0.0;
            if (magnitudeY <= 40.0) {
                const double sinhHalfY = sinh(0.5 * scaledY);
                const double sinHalfX = sin(0.5 * scaledX);
                const double denominator = 2.0 * (sinhHalfY * sinhHalfY + sinHalfX * sinHalfX);
                if (denominator == 0.0) {
                    atomicOr(failure, 1);
                    continue;
                }
                sinhRatio = sinh(scaledY) / denominator;
                sineRatio = sin(scaledX) / denominator;
            } else {
                const double q = exp(-magnitudeY);
                const double denominator = 1.0 + q * q - 2.0 * q * cos(scaledX);
                sinhRatio = copysign((1.0 - q * q) / denominator, scaledY);
                sineRatio = 2.0 * q * sin(scaledX) / denominator;
            }
            velocityX -= periodicScale * gamma[source] * sinhRatio;
            velocityY += periodicScale * gamma[source] * sineRatio;
        } else if (geometry.boundary == BoundaryKind::periodic) {
            // The symmetric nonzero self images have zero sine numerators.
            if (source == target)
                continue;
            const double dx = waveNumber * remainder(x[target] - x[source], geometry.boxLengthX);
            const double dy = waveNumber * remainder(y[target] - y[source], geometry.boxLengthY);
            const double sineX = sin(dx), sineY = sin(dy);
            const double sinHalfX = sin(0.5 * dx), sinHalfY = sin(0.5 * dy);
            for (int image = -geometry.periodicImageLayers; image <= geometry.periodicImageLayers;
                 ++image) {
                const double shiftedX = dx - twoPi * image;
                const double shiftedY = dy - twoPi * image;
                const double sinhHalfX = fabs(shiftedX) > 40.0 ? CUDART_INF : sinh(0.5 * shiftedX);
                const double sinhHalfY = fabs(shiftedY) > 40.0 ? CUDART_INF : sinh(0.5 * shiftedY);
                const double denominatorU = 2.0 * (sinhHalfX * sinhHalfX + sinHalfY * sinHalfY);
                const double denominatorV = 2.0 * (sinhHalfY * sinhHalfY + sinHalfX * sinHalfX);
                if (denominatorU == 0.0 || denominatorV == 0.0) {
                    atomicOr(failure, 1);
                    continue;
                }
                velocityX -= periodicScale * gamma[source] * sineY / denominatorU;
                velocityY += periodicScale * gamma[source] * sineX / denominatorV;
            }
        } else {
            if (source != target) {
                const double dx = x[target] - x[source];
                const double dy = y[target] - y[source];
                const double denominator = dx * dx + dy * dy;
                if (denominator == 0.0) {
                    atomicOr(failure, 1);
                } else {
                    const double coefficient = inverseTwoPi * gamma[source] / denominator;
                    velocityX -= coefficient * dy;
                    velocityY += coefficient * dx;
                }
            }
            const double sx = x[source] * inverseRadius, sy = y[source] * inverseRadius;
            const double a = 1.0 - (targetX * sx + targetY * sy);
            const double b = targetY * sx - targetX * sy;
            const double denominator = a * a + b * b;
            const double imageX = -a * sx - b * sy;
            const double imageY = -a * sy + b * sx;
            const double coefficient = -inverseTwoPi * gamma[source] * inverseRadius / denominator;
            velocityX -= coefficient * imageY;
            velocityY += coefficient * imageX;
        }
    }
    if (!isfinite(velocityX) || !isfinite(velocityY))
        atomicOr(failure, 1);
    else {
        u[target] = velocityX;
        v[target] = velocityY;
    }
}

class DoubleInteractions {
  public:
    using Circulation = double;

    explicit DoubleInteractions(const SimParams &params)
        : geometry_{params.boundary,   params.coreRadius * params.coreRadius,
                    params.boxLengthX, params.boxLengthY,
                    params.diskRadius, params.periodicImageLayers} {}

    void uploadCirculation(const std::vector<double> &gamma, double *device) const {
        cudaCheck(
            cudaMemcpy(device, gamma.data(), gamma.size() * sizeof(double), cudaMemcpyHostToDevice),
            "upload circulation to GPU");
    }

    void launch(int blocks, int threads, const double *x, const double *y, const double *gamma,
                double *u, double *v, std::size_t count, std::size_t begin, std::size_t end,
                int *failure) const {
        velocityKernel<<<blocks, threads>>>(x, y, gamma, u, v, count, begin, end, geometry_,
                                            failure);
    }

  private:
    DeviceGeometry geometry_;
};

} // namespace

void backendInitialize(int &, char **&) { cudaCheck(cudaFree(nullptr), "initialize CUDA"); }
void backendFinalize() {}
void backendAbort(int) {}
bool backendIsRoot() { return true; }
const char *backendName() { return "CUDA"; }
std::string backendRuntimeDetails() { return cuda_detail::runtimeDetails(); }
std::unique_ptr<VelocityKernel> makeBackendKernel(const SimParams &params) {
    return std::make_unique<cuda_detail::CudaKernel<DoubleInteractions>>(params);
}
