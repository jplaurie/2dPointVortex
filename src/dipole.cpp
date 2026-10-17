#include "dipole.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
struct Candidate {
    std::size_t first;
    std::size_t second;
    double distanceSquared;
};

struct RemovedEvent {
    double firstCirculation;
    double secondCirculation = 0.0;
    bool wallImage = false;
    bool upperRemoval = false;
};

struct RemovalPlan {
    std::vector<bool> selected;
    std::vector<RemovedEvent> events;
};

double displacement(double difference, double length, bool periodic) {
    return periodic ? std::remainder(difference, length) : difference;
}

bool candidateLess(const Candidate &left, const Candidate &right) {
    if (left.distanceSquared != right.distanceSquared)
        return left.distanceSquared < right.distanceSquared;
    return std::pair{left.first, left.second} < std::pair{right.first, right.second};
}

// Static balanced spatial tree with live-population counts. Removing matched points
// updates ancestors, allowing subsequent nearest-neighbor queries to skip dead subtrees.
class CandidateSearch {
  public:
    CandidateSearch(const VortexSystem &vortices, const SimParams &params)
        : vortices_(vortices), params_(params), matched_(vortices.size(), false),
          pointNodes_(vortices.size()), coordinates_(vortices.size()) {
        std::vector<std::size_t> indices(vortices.size());
        std::iota(indices.begin(), indices.end(), 0);
        for (std::size_t i = 0; i < vortices.size(); ++i) {
            coordinates_[i] = {
                displacement(vortices.x[i], params.boxLengthX, isPeriodicX(params.boundary)),
                displacement(vortices.y[i], params.boxLengthY, isPeriodicY(params.boundary))};
            scale_ = std::max({scale_, std::abs(vortices.x[i]), std::abs(vortices.y[i])});
        }
        nodes_.reserve(vortices.size());
        root_ = build(indices, 0, indices.size(), missing);
    }

    bool matched(std::size_t index) const { return matched_[index]; }

    void match(std::size_t index) {
        matched_[index] = true;
        const bool negative = std::signbit(vortices_.circulation[index]);
        for (auto node = pointNodes_[index]; node != missing; node = nodes_[node].parent) {
            if (vortices_.circulation[index] != 0.0)
                --nodes_[node].live[negative];
        }
    }

    std::optional<Candidate> nearest(std::size_t target) const {
        if (matched_[target] || vortices_.circulation[target] == 0.0)
            return std::nullopt;
        const double threshold = params_.dipoleRemovalDistance * params_.dipoleRemovalDistance;
        Candidate best{vortices_.size(), vortices_.size(),
                       params_.dipoleRemovalUpper ? std::numeric_limits<double>::infinity()
                                                  : threshold};
        if (isDisk(params_.boundary)) {
            const double radialSquared = vortices_.x[target] * vortices_.x[target] +
                                         vortices_.y[target] * vortices_.y[target];
            if (radialSquared > 0.0) {
                const double distance = (params_.diskRadius * params_.diskRadius - radialSquared) /
                                        std::sqrt(radialSquared);
                if (distance * distance < threshold)
                    best = {target, vortices_.size(), distance * distance};
            }
        }
        query(root_, target, best);
        if (best.first == vortices_.size() ||
            (!params_.dipoleRemovalUpper && !(best.distanceSquared < threshold)))
            return std::nullopt;
        return best;
    }

  private:
    static constexpr std::size_t missing = std::numeric_limits<std::size_t>::max();
    struct Node {
        std::size_t point, parent, left = missing, right = missing;
        std::array<double, 2> low, high;
        std::array<std::size_t, 2> live{};
        double minimumGamma, maximumGamma;
    };

    std::size_t build(std::vector<std::size_t> &indices, std::size_t begin, std::size_t end,
                      std::size_t parent) {
        if (begin == end)
            return missing;
        auto low = coordinates_[indices[begin]], high = low;
        for (std::size_t i = begin + 1; i < end; ++i)
            for (std::size_t axis = 0; axis < 2; ++axis) {
                low[axis] = std::min(low[axis], coordinates_[indices[i]][axis]);
                high[axis] = std::max(high[axis], coordinates_[indices[i]][axis]);
            }
        const std::size_t axis = high[0] - low[0] >= high[1] - low[1] ? 0 : 1;
        const auto middle = begin + (end - begin) / 2;
        std::nth_element(indices.begin() + begin, indices.begin() + middle, indices.begin() + end,
                         [&](std::size_t a, std::size_t b) {
                             if (coordinates_[a][axis] != coordinates_[b][axis])
                                 return coordinates_[a][axis] < coordinates_[b][axis];
                             return a < b;
                         });
        const auto point = indices[middle], node = nodes_.size();
        const double gamma = vortices_.circulation[point];
        nodes_.push_back({point, parent, missing, missing, low, high, {}, gamma, gamma});
        pointNodes_[point] = node;
        nodes_[node].left = build(indices, begin, middle, node);
        nodes_[node].right = build(indices, middle + 1, end, node);
        if (gamma != 0.0)
            nodes_[node].live[std::signbit(gamma)] = 1;
        for (auto child : {nodes_[node].left, nodes_[node].right}) {
            if (child == missing)
                continue;
            for (std::size_t sign = 0; sign < 2; ++sign)
                nodes_[node].live[sign] += nodes_[child].live[sign];
            nodes_[node].minimumGamma =
                std::min(nodes_[node].minimumGamma, nodes_[child].minimumGamma);
            nodes_[node].maximumGamma =
                std::max(nodes_[node].maximumGamma, nodes_[child].maximumGamma);
        }
        return node;
    }

    double lowerBound(std::size_t node, std::size_t target) const {
        if (node == missing)
            return std::numeric_limits<double>::infinity();
        double result = 0.0;
        for (std::size_t axis = 0; axis < 2; ++axis) {
            const bool periodic =
                axis == 0 ? isPeriodicX(params_.boundary) : isPeriodicY(params_.boundary);
            const double length = axis == 0 ? params_.boxLengthX : params_.boxLengthY;
            const double q = coordinates_[target][axis];
            const auto gap = [&](double coordinate) {
                return std::max({nodes_[node].low[axis] - coordinate, 0.0,
                                 coordinate - nodes_[node].high[axis]});
            };
            double distance = gap(q);
            if (periodic)
                distance = std::min({distance, gap(q - length), gap(q + length)});
            // Bounds use separately wrapped coordinates, while exact pair distances use
            // the historical difference-then-wrap calculation. Round outward to keep ties.
            const double slack = 32.0 * std::numeric_limits<double>::epsilon() *
                                 std::max(scale_, periodic ? length : 0.0);
            distance = std::max(0.0, distance - slack);
            result += distance * distance;
        }
        return result;
    }

    void query(std::size_t node, std::size_t target, Candidate &best) const {
        if (node == missing ||
            nodes_[node].live[!std::signbit(vortices_.circulation[target])] == 0 ||
            lowerBound(node, target) > best.distanceSquared)
            return;
        const bool neutralOnly =
            isPeriodicY(params_.boundary) && params_.dipoleReinjection == ReinjectionMode::none;
        const double oppositeGamma = -vortices_.circulation[target];
        if (neutralOnly && (oppositeGamma < nodes_[node].minimumGamma ||
                            oppositeGamma > nodes_[node].maximumGamma))
            return;
        const auto source = nodes_[node].point;
        if (!matched_[source] && vortices_.circulation[source] != 0.0 &&
            std::signbit(vortices_.circulation[source]) !=
                std::signbit(vortices_.circulation[target]) &&
            (!neutralOnly || vortices_.circulation[source] == oppositeGamma)) {
            const auto first = std::min(source, target), second = std::max(source, target);
            const double dx = displacement(vortices_.x[first] - vortices_.x[second],
                                           params_.boxLengthX, isPeriodicX(params_.boundary));
            const double dy = displacement(vortices_.y[first] - vortices_.y[second],
                                           params_.boxLengthY, isPeriodicY(params_.boundary));
            const double distanceSquared = dx * dx + dy * dy;
            if (std::isnan(distanceSquared))
                throw std::runtime_error("dipole distance is outside the supported numeric range");
            const Candidate candidate{first, second, distanceSquared};
            if (candidateLess(candidate, best))
                best = candidate;
        }
        auto firstChild = nodes_[node].left, secondChild = nodes_[node].right;
        if (lowerBound(secondChild, target) < lowerBound(firstChild, target))
            std::swap(firstChild, secondChild);
        query(firstChild, target, best);
        query(secondChild, target, best);
    }

    const VortexSystem &vortices_;
    const SimParams &params_;
    std::vector<bool> matched_;
    std::vector<std::size_t> pointNodes_;
    std::vector<std::array<double, 2>> coordinates_;
    std::vector<Node> nodes_;
    std::size_t root_ = missing;
    double scale_ = 0.0;
};

RemovalPlan selectRemovals(const VortexSystem &vortices, const SimParams &params) {
    struct Entry {
        Candidate candidate;
        std::size_t owner;
    };
    const auto later = [](const Entry &a, const Entry &b) {
        return candidateLess(b.candidate, a.candidate);
    };
    std::priority_queue<Entry, std::vector<Entry>, decltype(later)> queue(later);
    CandidateSearch search(vortices, params);
    for (std::size_t i = 0; i < vortices.size(); ++i)
        if (const auto candidate = search.nearest(i))
            queue.push({*candidate, i});

    const double lowerSquared = params.dipoleRemovalDistance * params.dipoleRemovalDistance;
    const double upperSquared =
        params.dipoleRemovalUpperDistance * params.dipoleRemovalUpperDistance;
    RemovalPlan plan{std::vector<bool>(vortices.size(), false), {}};
    while (!queue.empty()) {
        const auto [candidate, owner] = queue.top();
        queue.pop();
        if (search.matched(owner))
            continue;
        const bool wallImage = candidate.second == vortices.size();
        if (search.matched(candidate.first) || (!wallImage && search.matched(candidate.second))) {
            // Deletions can only increase this owner's nearest distance. Refresh stale
            // lower bounds lazily; the first valid heap entry is the global closest pair.
            if (const auto next = search.nearest(owner))
                queue.push({*next, owner});
            continue;
        }
        search.match(candidate.first);
        if (!wallImage)
            search.match(candidate.second);
        const bool lowerRemoval = candidate.distanceSquared < lowerSquared;
        const bool upperRemoval =
            !wallImage && params.dipoleRemovalUpper && candidate.distanceSquared > upperSquared;
        if (!lowerRemoval && !upperRemoval)
            continue;
        plan.selected[candidate.first] = true;
        if (wallImage)
            plan.events.push_back({vortices.circulation[candidate.first], 0.0, true, false});
        else {
            plan.selected[candidate.second] = true;
            plan.events.push_back({vortices.circulation[candidate.first],
                                   vortices.circulation[candidate.second], false, upperRemoval});
        }
    }
    return plan;
}

void keepUnselectedVortices(VortexSystem &vortices, const std::vector<bool> &selected) {
    const std::size_t selectedCount =
        static_cast<std::size_t>(std::count(selected.begin(), selected.end(), true));
    VortexSystem survivors;
    survivors.reserve(vortices.size() - selectedCount);

    for (std::size_t index = 0; index < vortices.size(); ++index) {
        if (!selected[index])
            survivors.pushBack(vortices.x[index], vortices.y[index],
                               vortices.circulation[index]);
    }
    vortices = std::move(survivors);
}
} // namespace

DipoleManager::DipoleManager(const SimParams &params)
    : params_(params), random_(params.randomSeed ^ 0xd1b54a32d192ed03ULL) {}

DipoleManager::DipoleManager(const SimParams &params, const DipoleEventState &state)
    : params_(params), random_(params.randomSeed ^ 0xd1b54a32d192ed03ULL),
      removedPairs_(state.removedPairs), removedUpperPairs_(state.removedUpperPairs),
      reinjectedPairs_(state.reinjectedPairs) {
    if (!state.randomEngineState.empty()) {
        std::istringstream input(state.randomEngineState);
        if (!(input >> random_))
            throw std::runtime_error("invalid random-generator state in checkpoint");
    }
}

std::size_t DipoleManager::process(VortexSystem &vortices) {
    if (!params_.dipoleRemoval || vortices.size() == 0)
        return 0;

    vortices.validate();
    const RemovalPlan plan = selectRemovals(vortices, params_);
    if (plan.events.empty())
        return 0;

    const std::size_t originalPopulation = vortices.size();
    keepUnselectedVortices(vortices, plan.selected);

    removedPairs_ += plan.events.size();
    removedUpperPairs_ += static_cast<std::size_t>(
        std::count_if(plan.events.begin(), plan.events.end(),
                      [](const RemovedEvent &event) { return event.upperRemoval; }));

    if (params_.dipoleReinjection != ReinjectionMode::none) {
        for (const RemovedEvent &event : plan.events) {
            if (event.wallImage)
                injectSingle(vortices, event.firstCirculation);
            else
                injectPair(vortices, event.firstCirculation, event.secondCirculation,
                           originalPopulation);
        }
        reinjectedPairs_ += plan.events.size();
    }
    return plan.events.size();
}

void DipoleManager::injectSingle(VortexSystem &vortices, double circulation) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const double radius = params_.diskRadius * std::sqrt(unit(random_));
    const double angle = 2.0 * std::numbers::pi * unit(random_);
    vortices.pushBack(radius * std::cos(angle), radius * std::sin(angle), circulation);
}

void DipoleManager::injectPair(VortexSystem &vortices, double firstCirculation,
                               double secondCirculation, std::size_t population) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const bool periodic = isPeriodicY(params_.boundary);
    const double area = periodic ? params_.boxLengthX * params_.boxLengthY
                                 : std::numbers::pi * params_.diskRadius * params_.diskRadius;
    const double spacing = std::sqrt(area / static_cast<double>(population));

    const auto randomPosition = [&]() {
        if (periodic)
            return std::pair{(unit(random_) - 0.5) * params_.boxLengthX,
                             (unit(random_) - 0.5) * params_.boxLengthY};
        const double radius = params_.diskRadius * std::sqrt(unit(random_));
        const double angle = 2.0 * std::numbers::pi * unit(random_);
        return std::pair{radius * std::cos(angle), radius * std::sin(angle)};
    };

    auto first = randomPosition();
    auto second = randomPosition();
    if (params_.dipoleReinjection == ReinjectionMode::paired) {
        constexpr std::size_t maximumAttempts = 100000;
        bool placed = false;
        for (std::size_t attempt = 0; attempt < maximumAttempts; ++attempt) {
            first = randomPosition();
            const double angle = 2.0 * std::numbers::pi * unit(random_);
            second = {first.first + spacing * std::cos(angle),
                      first.second + spacing * std::sin(angle)};
            if (periodic) {
                second.first = std::remainder(second.first, params_.boxLengthX);
                second.second = std::remainder(second.second, params_.boxLengthY);
                placed = true;
                break;
            }
            if (second.first * second.first + second.second * second.second <
                params_.diskRadius * params_.diskRadius) {
                placed = true;
                break;
            }
        }
        if (!placed)
            throw std::runtime_error("could not find a valid paired reinjection position");
    }
    vortices.pushBack(first.first, first.second, firstCirculation);
    vortices.pushBack(second.first, second.second, secondCirculation);
}

DipoleEventState DipoleManager::state() const {
    std::ostringstream output;
    output << random_;
    return {removedPairs_, reinjectedPairs_, output.str(), removedUpperPairs_};
}
