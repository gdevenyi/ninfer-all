#include "serve/decision_l0.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ninfer::serve {

namespace {

constexpr double kMarginalEps = 1e-12;
constexpr double kPriorEps    = 1e-8;

std::size_t argmax_index(std::span<const double> values) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (values[i] > values[best]) { best = i; }
    }
    return best;
}

} // namespace

double l0_effective_prior_strength(const L0Options& options) noexcept {
    if (options.prior_strength) { return *options.prior_strength; }
    switch (options.prior) {
    case DecisionPrior::Batch:
        return kDefaultL0BatchPriorStrength;
    case DecisionPrior::ContentFree:
        return kDefaultL0ContentFreePriorStrength;
    case DecisionPrior::None:
        return 0.0;
    }
    return 0.0;
}

std::array<std::string_view, 3> l0_content_free_probes() noexcept {
    return {"N/A", "", "[MASK]"};
}

std::vector<std::vector<std::size_t>>
l0_cyclic_shifts(std::size_t k, std::optional<std::size_t> max_permutations) {
    if (k == 0) { return {}; }
    const std::size_t n =
        max_permutations ? std::max<std::size_t>(1, std::min(k, *max_permutations)) : k;
    std::vector<std::vector<std::size_t>> shifts;
    shifts.reserve(n);
    for (std::size_t s = 0; s < n; ++s) {
        std::vector<std::size_t> perm(k);
        for (std::size_t j = 0; j < k; ++j) { perm[j] = (j + s) % k; }
        shifts.push_back(std::move(perm));
    }
    return shifts;
}

std::vector<std::vector<std::size_t>>
l0_canonical_shifts(std::span<const std::string> option_texts,
                    std::optional<std::size_t> max_permutations) {
    const std::size_t k = option_texts.size();
    if (k == 0) { return {}; }
    std::vector<std::size_t> canon(k);
    std::iota(canon.begin(), canon.end(), std::size_t{0});
    std::sort(canon.begin(), canon.end(), [&](std::size_t a, std::size_t b) {
        if (option_texts[a] != option_texts[b]) { return option_texts[a] < option_texts[b]; }
        return a < b;
    });
    std::vector<std::vector<std::size_t>> shifts = l0_cyclic_shifts(k, max_permutations);
    for (std::vector<std::size_t>& perm : shifts) {
        for (std::size_t& entry : perm) { entry = canon[entry]; }
    }
    return shifts;
}

std::vector<std::size_t> l0_spread_order(std::size_t count) {
    if (count == 0) { return {}; }
    std::vector<std::size_t> order;
    order.reserve(count);
    std::vector<bool> seen(count, false);
    order.push_back(0);
    seen[0] = true;
    for (std::size_t d = 2; order.size() < count && d <= 4 * count; d *= 2) {
        for (std::size_t num = 1; num < d && order.size() < count; num += 2) {
            const std::size_t s = (count * num / d) % count;
            if (!seen[s]) {
                seen[s] = true;
                order.push_back(s);
            }
        }
    }
    for (std::size_t s = 0; s < count && order.size() < count; ++s) {
        if (!seen[s]) {
            seen[s] = true;
            order.push_back(s);
        }
    }
    return order;
}

std::vector<double> l0_mean_prior(std::span<const std::vector<double>> distributions) {
    if (distributions.empty()) { return {}; }
    const std::size_t k = distributions.front().size();
    if (k == 0) { return {}; }
    std::vector<double> mean(k, 0.0);
    for (const std::vector<double>& dist : distributions) {
        if (dist.size() != k) {
            throw std::invalid_argument("l0_mean_prior: mismatched distribution sizes");
        }
        for (std::size_t j = 0; j < k; ++j) { mean[j] += dist[j]; }
    }
    const double inv = 1.0 / static_cast<double>(distributions.size());
    double total     = 0.0;
    for (double& value : mean) {
        value = std::max(value * inv, kPriorEps);
        total += value;
    }
    for (double& value : mean) { value /= total; }
    return mean;
}

std::vector<double> l0_apply_prior(std::span<const double> p_raw, std::span<const double> prior,
                                   double strength) {
    if (p_raw.size() != prior.size()) {
        throw std::invalid_argument("l0_apply_prior: mismatched vector sizes");
    }
    const std::size_t k = p_raw.size();
    if (k == 0) { return {}; }
    std::vector<double> out(k, 0.0);
    double total = 0.0;
    for (std::size_t j = 0; j < k; ++j) {
        const double denom =
            strength == 0.0 ? 1.0 : std::pow(std::max(prior[j], kPriorEps), strength);
        out[j] = std::max(p_raw[j] / std::max(denom, kPriorEps), kPriorEps);
        total += out[j];
    }
    for (double& value : out) { value /= total; }
    return out;
}

std::vector<double> l0_marginalize(std::span<const std::vector<double>> p_by_perm,
                                   std::span<const std::vector<std::size_t>> perms,
                                   L0Combine combine) {
    if (p_by_perm.size() != perms.size() || p_by_perm.empty()) {
        throw std::invalid_argument("l0_marginalize: permutations and probabilities must align");
    }
    const std::size_t p_count = p_by_perm.size();
    const std::size_t k       = perms.front().size();
    if (k == 0) { return {}; }
    std::vector<double> accum(k, 0.0);
    for (std::size_t s = 0; s < p_count; ++s) {
        if (p_by_perm[s].size() != k || perms[s].size() != k) {
            throw std::invalid_argument("l0_marginalize: inconsistent option count");
        }
        for (std::size_t j = 0; j < k; ++j) {
            const std::size_t opt = perms[s][j];
            if (opt >= k) {
                throw std::invalid_argument("l0_marginalize: permutation index out of range");
            }
            if (combine == L0Combine::LogMean) {
                accum[opt] += std::log(std::max(p_by_perm[s][j], kMarginalEps));
            } else {
                accum[opt] += p_by_perm[s][j];
            }
        }
    }
    const double inv = 1.0 / static_cast<double>(p_count);
    std::vector<double> out(k, 0.0);
    if (combine == L0Combine::LogMean) {
        for (double& value : accum) { value *= inv; }
        const double top = *std::max_element(accum.begin(), accum.end());
        double total     = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            out[i] = std::exp(accum[i] - top);
            total += out[i];
        }
        for (double& value : out) { value /= total; }
    } else {
        double total = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            out[i] = accum[i] * inv;
            total += out[i];
        }
        if (total > 0.0) {
            for (double& value : out) { value /= total; }
        }
    }
    return out;
}

double l0_log_margin(std::span<const double> probs) {
    if (probs.size() < 2) { return std::numeric_limits<double>::infinity(); }
    double top1 = -std::numeric_limits<double>::infinity();
    double top2 = -std::numeric_limits<double>::infinity();
    for (const double p : probs) {
        if (p >= top1) {
            top2 = top1;
            top1 = p;
        } else if (p > top2) {
            top2 = p;
        }
    }
    return std::log(std::max(top1, kMarginalEps)) - std::log(std::max(top2, kMarginalEps));
}

double l0_flip_rate(std::span<const std::vector<double>> p_by_perm,
                    std::span<const std::vector<std::size_t>> perms) {
    if (p_by_perm.size() != perms.size() || p_by_perm.size() <= 1) { return 0.0; }
    const std::size_t first_winner = perms[0].at(argmax_index(p_by_perm[0]));
    std::size_t flips              = 0;
    for (std::size_t s = 1; s < p_by_perm.size(); ++s) {
        const std::size_t winner = perms[s].at(argmax_index(p_by_perm[s]));
        if (winner != first_winner) { ++flips; }
    }
    return static_cast<double>(flips) / static_cast<double>(p_by_perm.size() - 1);
}

} // namespace ninfer::serve
