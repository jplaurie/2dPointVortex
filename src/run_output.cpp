#include "run_output.h"
#include "backend.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

namespace {
bool sameFile(const std::filesystem::path &left, const std::filesystem::path &right) {
    return std::filesystem::weakly_canonical(left) == std::filesystem::weakly_canonical(right) ||
           (std::filesystem::exists(left) && std::filesystem::exists(right) &&
            std::filesystem::equivalent(left, right));
}

void prepareManagedPaths(const RunPaths &paths, bool overwrite) {
    const auto files = {paths.trajectory, paths.diagnostics, paths.resolvedParameters};
    const auto directories = {paths.checkpoints, paths.segments};
    const auto exists = [](const auto &path) {
        return std::filesystem::exists(std::filesystem::symlink_status(path));
    };
    if (!overwrite) {
        if (std::any_of(files.begin(), files.end(), exists) ||
            std::any_of(directories.begin(), directories.end(), exists))
            throw std::runtime_error(
                "run directory already contains solver output: " + paths.directory.string() +
                " (choose another runDirectory or set overwriteRun true)");
        return;
    }
    for (const auto &path : files)
        std::filesystem::remove(path);
    for (const auto &path : directories)
        std::filesystem::remove_all(path);
}

void protectInputFiles(const std::filesystem::path &destination, const std::string &parameterFile,
                       const SimParams &params) {
    for (const std::string &input :
         {parameterFile, params.initialConditionFile, params.restartFile}) {
        if (!input.empty() && sameFile(destination, input))
            throw std::runtime_error("output path would overwrite input file: " + input);
    }
}

// A path can depend on a link inside a managed directory even when its final
// target is outside. Check each entry before following the link or processing "..".
std::filesystem::path resolveProtectedInput(std::filesystem::path base,
                                            const std::filesystem::path &input,
                                            const std::array<std::filesystem::path, 5> &managed,
                                            unsigned depth = 0) {
    if (depth > 64)
        throw std::runtime_error("too many symbolic links in input path: " + input.string());
    if (input.has_root_path())
        base = input.root_path();
    for (const auto &part : input.relative_path()) {
        if (part.empty() || part == ".")
            continue;
        if (part == "..") {
            base = base.parent_path();
            continue;
        }
        const auto entry = base / part;
        if (std::find(managed.begin(), managed.end(), entry) != managed.end())
            throw std::runtime_error("managed output directory contains input file path: " +
                                     entry.string());
        if (std::filesystem::is_symlink(entry))
            base = resolveProtectedInput(base, std::filesystem::read_symlink(entry), managed,
                                         depth + 1);
        else
            base = entry;
    }
    return base;
}

void protectManagedInputs(const RunPaths &paths, const std::string &parameterFile,
                          const SimParams &params) {
    protectInputFiles(paths.resolvedParameters, parameterFile, params);
    protectInputFiles(paths.resolvedParameters.string() + ".tmp", parameterFile, params);
    const auto directory =
        std::filesystem::weakly_canonical(std::filesystem::absolute(paths.directory));
    const std::array managed{
        directory / paths.checkpoints.filename(), directory / paths.segments.filename(),
        directory / paths.trajectory.filename(), directory / paths.diagnostics.filename(),
        directory / paths.resolvedParameters.filename()};
    for (const auto &input : {parameterFile, params.initialConditionFile, params.restartFile})
        if (!input.empty())
            resolveProtectedInput({}, std::filesystem::absolute(input), managed);
}

} // namespace

void validateCheckpointDestination(const RunPaths &paths, std::size_t index,
                                   const std::string &parameterFile, const SimParams &params) {
    const std::filesystem::path destination = checkpointPath(paths.checkpoints, index);
    protectInputFiles(destination, parameterFile, params);
    protectInputFiles(destination.string() + ".tmp", parameterFile, params);
    if (sameFile(destination, paths.trajectory) || sameFile(destination, paths.diagnostics))
        throw std::runtime_error("checkpoint and CSV output paths must be different");
}

RunWriters openRunWriters(const RunPaths &paths, const SimParams &params,
                          const std::string &parameterFile, const OutputSchedule &schedule,
                          std::size_t firstCheckpointIndex) {
    // Check every managed destination before replacing any existing artefact.
    const std::filesystem::path trajectoryPath =
        std::filesystem::weakly_canonical(paths.trajectory);
    const std::filesystem::path diagnosticsPath =
        std::filesystem::weakly_canonical(paths.diagnostics);
    if (sameFile(trajectoryPath, diagnosticsPath))
        throw std::runtime_error("managed trajectory and diagnostics paths must be different");

    protectInputFiles(trajectoryPath, parameterFile, params);
    protectInputFiles(diagnosticsPath, parameterFile, params);
    protectManagedInputs(paths, parameterFile, params);
    validateCheckpointDestination(paths, firstCheckpointIndex, parameterFile, params);

    prepareManagedPaths(paths, params.overwriteRun);
    RunWriters writers{TrajectoryWriter(paths.trajectory.string(), false),
                       DiagnosticsWriter(paths.diagnostics.string(), false)};
    std::cout << "backend=" << backendName() << '\n'
              << "trajectory=" << std::filesystem::absolute(paths.trajectory).lexically_normal()
              << " interval=" << schedule.trajectory.interval << '\n'
              << "diagnostics=" << std::filesystem::absolute(paths.diagnostics).lexically_normal()
              << " interval=" << schedule.diagnostics.interval << '\n'
              << "checkpoints=" << std::filesystem::absolute(paths.checkpoints).lexically_normal()
              << " interval=" << schedule.checkpoint.interval << '\n'
              << std::flush;
    return writers;
}
