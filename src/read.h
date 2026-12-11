#ifndef POINT_VORTEX_READ_H
#define POINT_VORTEX_READ_H
#include "params.h"
#include "vortex.h"
#include <optional>
#include <string>
struct InitialConditionMetadata {
    std::optional<std::string> geometry;
    std::optional<double> boxLength;
    std::optional<double> diskRadius;
};
struct InitialConditionData {
    VortexSystem vortices;
    InitialConditionMetadata metadata;
};

SimParams loadParams(const std::string &filename);
InitialConditionData loadInitialCondition(const std::string &filename);
#endif
