#ifndef POINT_VORTEX_PRINT_H
#define POINT_VORTEX_PRINT_H
#include "compute.h"
#include "dipole.h"
#include "params.h"
#include "vortex.h"
#include <fstream>
#include <string>
class TrajectoryWriter {
  public:
    TrajectoryWriter(const std::string &filename, bool overwrite);
    void write(double time, std::size_t frame, const VortexSystem &vortices,
               const VelocityField &velocity);

  private:
    std::ofstream output_;
};
struct DiagnosticsSample {
    Invariants current;
    Invariants globalDelta;
    Invariants segmentDelta;
    DipoleCounts dipoles;
};

DiagnosticsSample makeDiagnosticsSample(const Invariants &current, const Invariants &initial,
                                        const Invariants &segmentReference, DipoleCounts dipoles);

class DiagnosticsWriter {
  public:
    DiagnosticsWriter(const std::string &filename, bool overwrite);
    void write(double time, std::size_t frame, const DiagnosticsSample &sample);

  private:
    std::ofstream output_;
};
void writeRunProvenance(const SimParams &params, const std::string &parameterFile,
                        const std::string &backend, const std::string &runtimeDetails,
                        double startTime, std::size_t startFrame, bool restarting,
                        std::size_t startingPopulation, double startingTimeStep);
void printDiagnostics(double time, std::size_t steps, BoundaryKind boundary,
                      const DiagnosticsSample &sample);
#endif
