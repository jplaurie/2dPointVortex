#ifndef POINT_VORTEX_RUN_OUTPUT_H
#define POINT_VORTEX_RUN_OUTPUT_H

#include "checkpoint.h"
#include "params.h"
#include "print.h"

struct RunWriters {
    TrajectoryWriter trajectory;
    DiagnosticsWriter diagnostics;
};

RunWriters openRunWriters(const RunPaths &paths, const SimParams &params,
                          const std::string &parameterFile, const OutputSchedule &schedule,
                          std::size_t firstCheckpointIndex);
void validateCheckpointDestination(const RunPaths &paths, std::size_t index,
                                   const std::string &parameterFile, const SimParams &params);

#endif
