#ifndef POINT_VORTEX_TEMPORARY_OUTPUT_H
#define POINT_VORTEX_TEMPORARY_OUTPUT_H

#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>

// Create the staging directory exclusively on the destination filesystem so the
// final rename is atomic. An interrupted write cannot reuse someone else's file.
class TemporaryOutput {
  public:
    explicit TemporaryOutput(const std::filesystem::path &destination) {
        std::random_device random;
        for (int attempt = 0; attempt < 32; ++attempt) {
            directory_ = destination.parent_path() / (".point_vortex_" + std::to_string(random()));
            if (std::filesystem::create_directory(directory_))
                return;
        }
        throw std::runtime_error("cannot create temporary output near " + destination.string());
    }

    TemporaryOutput(const TemporaryOutput &) = delete;
    TemporaryOutput &operator=(const TemporaryOutput &) = delete;

    ~TemporaryOutput() {
        std::error_code error;
        std::filesystem::remove_all(directory_, error);
    }

    [[nodiscard]] std::filesystem::path path() const { return directory_ / "output"; }

  private:
    std::filesystem::path directory_;
};

#endif
