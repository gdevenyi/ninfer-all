#pragma once

// Thread-safe sliding-window escalation cap for decision reasoning (CoT). Reservations are settled
// and recorded under a mutex before generation runs so concurrent callers share one budget without
// blocking each other during inference, and quiet periods cannot bank bursts past the window.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::serve {

inline constexpr std::size_t kDefaultDecisionCotWindow = 1000;

struct DecisionBudgetStats {
    std::uint64_t decisions = 0;
    std::uint64_t escalated = 0;
    double cot_share        = 0.0;
    // Present when cot_window > 0; absent when cot_window == 0 (all-time cap).
    std::optional<double> window_cot_share;
};

class DecisionCoTBudget {
  public:
    // `max_cot_share`: optional cap in [0, 1]; nullopt removes the cap while still tracking stats.
    // `cot_window`: sliding window size in decisions; 0 counts every decision since startup.
    explicit DecisionCoTBudget(std::optional<double> max_cot_share = std::nullopt,
                               std::size_t cot_window              = kDefaultDecisionCotWindow);

    // Records `n_new` decisions and reserves escalation slots for the leading prefix of
    // `want_sorted` (indices in [0, n_new), ordered lowest-confidence first) that fits the cap.
    // Returns the chosen indices in `want_sorted` order.
    [[nodiscard]] std::vector<std::size_t> reserve(std::size_t n_new,
                                                   std::span<const std::size_t> want_sorted);

    [[nodiscard]] DecisionBudgetStats stats() const;
    [[nodiscard]] std::optional<double> max_cot_share() const noexcept { return max_cot_share_; }
    [[nodiscard]] std::size_t cot_window() const noexcept { return cot_window_; }

  private:
    [[nodiscard]] std::size_t allowed_locked(std::size_t n_new, std::size_t n_want) const noexcept;

    std::optional<double> max_cot_share_;
    std::size_t cot_window_ = kDefaultDecisionCotWindow;
    mutable std::mutex mutex_;
    std::uint64_t decisions_ = 0;
    std::uint64_t escalated_ = 0;
    std::deque<bool> recent_;
    std::size_t recent_escalated_ = 0;
};

} // namespace ninfer::serve
