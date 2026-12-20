#pragma once

// Stateless AnyJev L0 cyclic-rotation debiasing, van der Corput adaptive shift ordering,
// zero-label prior correction (content-free probes and batch means), and log-odds margin math.

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

inline constexpr double kDefaultL0AdaptiveMargin             = 8.5;
inline constexpr std::size_t kDefaultL0AdaptiveWave          = 2;
inline constexpr std::size_t kDefaultL0AdaptiveMinShifts     = 2;
inline constexpr std::size_t kDefaultL0MinPriorN             = 8;
inline constexpr double kDefaultL0BatchPriorStrength         = 0.75;
inline constexpr double kDefaultL0ContentFreePriorStrength   = 1.0;

// Order-bias handling for choice questions: none (single pass), Runoff (pointwise shortlist +
// balanced listings), or AnyJev L0 (cyclic shifts + optional prior correction).
enum class DecisionDebias { None, Runoff, L0 };

// How L0 combines per-shift distributions in option space: LogMean (geometric mean, analytically
// cancels additive position bias in logit space) or Mean (arithmetic mean).
enum class L0Combine { LogMean, Mean };

// Label-free prior estimation for L0: none, content_free ("N/A", "", "[MASK]"), or batch mean.
enum class DecisionPrior { None, ContentFree, Batch };

struct L0Options {
    // Rotate a canonical option order sorted by (text, original_index) instead of the caller's
    // order, making the prompts a function of the option set (strict order invariance even under
    // partial/adaptive shift budgets).
    bool canonical_order = false;
    // Cap the number of cyclic shifts read (default: all K shifts).
    std::optional<std::size_t> max_permutations;
    L0Combine combine   = L0Combine::LogMean;
    DecisionPrior prior = DecisionPrior::None;
    // Exponent applied to the prior before dividing (0..1); defaults to 0.75 for Batch, 1.0 for
    // ContentFree, and 0.0 for None.
    std::optional<double> prior_strength;
    std::size_t min_prior_n = kDefaultL0MinPriorN;
    // Adaptive shift budget: walk shifts in van der Corput spread order in waves of `adaptive_wave`
    // and stop early once `shifts_used >= adaptive_min_shifts` and `l0_log_margin >= adaptive_margin`.
    bool adaptive_shifts            = false;
    std::size_t adaptive_wave       = kDefaultL0AdaptiveWave;
    std::size_t adaptive_min_shifts = kDefaultL0AdaptiveMinShifts;
    double adaptive_margin          = kDefaultL0AdaptiveMargin;
};

struct L0Diagnostics {
    std::size_t shifts_used        = 0;
    std::size_t permutations_total = 0;
    double order_flip_raw          = 0.0;
    double order_flip_l0           = 0.0;
    std::string prior_method       = "none";
    double prior_strength          = 0.0;
};

// Effective exponent applied to the configured prior (0..1).
[[nodiscard]] double l0_effective_prior_strength(const L0Options& options) noexcept;

// Standard content-free probe strings used to estimate a label prior without labels.
[[nodiscard]] std::array<std::string_view, 3> l0_content_free_probes() noexcept;

// Cyclic shifts of 0..k-1: perm[j] = (j + s) % k for s in 0..n-1, where n = k or
// clamp(*max_permutations, 1, k).
[[nodiscard]] std::vector<std::vector<std::size_t>>
l0_cyclic_shifts(std::size_t k, std::optional<std::size_t> max_permutations = std::nullopt);

// Cyclic shifts over the canonical order of `option_texts` (sorted by (text, original_index)).
// Every returned permutation still maps shown position j -> original option index.
[[nodiscard]] std::vector<std::vector<std::size_t>>
l0_canonical_shifts(std::span<const std::string> option_texts,
                    std::optional<std::size_t> max_permutations = std::nullopt);

// Van der Corput spread order of 0..count-1: 0, count/2, count/4, 3*count/4, ...
[[nodiscard]] std::vector<std::size_t> l0_spread_order(std::size_t count);

// Elementwise mean of `distributions` (all length K), clamped to >= 1e-8 and renormalized.
[[nodiscard]] std::vector<double>
l0_mean_prior(std::span<const std::vector<double>> distributions);

// Contextual prior correction: normalize(p_raw / pow(max(prior, 1e-8), strength)), clamped >= 1e-8.
[[nodiscard]] std::vector<double> l0_apply_prior(std::span<const double> p_raw,
                                                 std::span<const double> prior,
                                                 double strength = 1.0);

// Marginalize per-permutation position-space distributions `p_by_perm[s][j]` back into original
// option space `out[i]` using `perms[s][j] = original option index`.
[[nodiscard]] std::vector<double>
l0_marginalize(std::span<const std::vector<double>> p_by_perm,
               std::span<const std::vector<std::size_t>> perms,
               L0Combine combine = L0Combine::LogMean);

// Top-1 minus top-2 probability in log space: log(max(p_1, 1e-12)) - log(max(p_2, 1e-12)).
// Returns +infinity when `probs.size() < 2`.
[[nodiscard]] double l0_log_margin(std::span<const double> probs);

// Fraction of permutations after the first whose option-space argmax disagrees with permutation 0.
[[nodiscard]] double l0_flip_rate(std::span<const std::vector<double>> p_by_perm,
                                  std::span<const std::vector<std::size_t>> perms);

} // namespace ninfer::serve
