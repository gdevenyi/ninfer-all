#include "serve/decision_budget.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::serve {

DecisionCoTBudget::DecisionCoTBudget(std::optional<double> max_cot_share, std::size_t cot_window)
    : max_cot_share_(max_cot_share), cot_window_(cot_window) {
    if (max_cot_share_ && (!std::isfinite(*max_cot_share_) || *max_cot_share_ < 0.0 ||
                           *max_cot_share_ > 1.0)) {
        throw std::invalid_argument("decision max_cot_share must be between 0 and 1");
    }
}

std::size_t DecisionCoTBudget::allowed_locked(std::size_t n_new,
                                              std::size_t n_want) const noexcept {
    if (!max_cot_share_) { return n_want; }
    const double share = *max_cot_share_;
    if (cot_window_ == 0) {
        const double cap =
            std::ceil(share * static_cast<double>(decisions_ + n_new) - 1e-9);
        const std::uint64_t limit = cap > 0.0 ? static_cast<std::uint64_t>(cap) : 0;
        const std::uint64_t avail = limit > escalated_ ? (limit - escalated_) : 0;
        return static_cast<std::size_t>(
            std::min<std::uint64_t>(avail, static_cast<std::uint64_t>(n_want)));
    }
    if (n_new >= cot_window_) {
        const double cap        = std::ceil(share * static_cast<double>(n_new) - 1e-9);
        const std::size_t limit = cap > 0.0 ? static_cast<std::size_t>(cap) : 0;
        return std::min(limit, n_want);
    }
    const std::size_t drop =
        (recent_.size() + n_new > cot_window_) ? (recent_.size() + n_new - cot_window_) : 0;
    const std::size_t old_len = recent_.size() - drop;
    std::size_t old_sum       = recent_escalated_;
    if (drop > 0) {
        if (drop <= old_len) {
            for (std::size_t i = 0; i < drop; ++i) {
                if (recent_[i]) { --old_sum; }
            }
        } else {
            old_sum = 0;
            for (std::size_t i = drop; i < recent_.size(); ++i) {
                if (recent_[i]) { ++old_sum; }
            }
        }
    }
    const double cap        = std::ceil(share * static_cast<double>(old_len + n_new) - 1e-9);
    const std::size_t limit = cap > 0.0 ? static_cast<std::size_t>(cap) : 0;
    const std::size_t avail = limit > old_sum ? (limit - old_sum) : 0;
    return std::min(avail, n_want);
}

std::vector<std::size_t> DecisionCoTBudget::reserve(std::size_t n_new,
                                                    std::span<const std::size_t> want_sorted) {
    if (n_new == 0) { return {}; }
    std::lock_guard lock(mutex_);
    std::vector<std::size_t> unique_want;
    unique_want.reserve(want_sorted.size());
    std::vector<bool> seen(n_new, false);
    for (const std::size_t index : want_sorted) {
        if (index < n_new && !seen[index]) {
            seen[index] = true;
            unique_want.push_back(index);
        }
    }
    const std::size_t allow = allowed_locked(n_new, unique_want.size());
    std::vector<std::size_t> chosen(unique_want.begin(),
                                    unique_want.begin() + static_cast<std::ptrdiff_t>(allow));
    std::vector<bool> picked(n_new, false);
    for (const std::size_t index : chosen) { picked[index] = true; }
    decisions_ += n_new;
    escalated_ += chosen.size();
    if (cot_window_ > 0) {
        for (std::size_t i = 0; i < n_new; ++i) {
            const bool esc = picked[i];
            recent_.push_back(esc);
            if (esc) { ++recent_escalated_; }
            while (recent_.size() > cot_window_) {
                if (recent_.front()) { --recent_escalated_; }
                recent_.pop_front();
            }
        }
    }
    return chosen;
}

DecisionBudgetStats DecisionCoTBudget::stats() const {
    std::lock_guard lock(mutex_);
    DecisionBudgetStats out;
    out.decisions = decisions_;
    out.escalated = escalated_;
    out.cot_share = decisions_ > 0
                        ? static_cast<double>(escalated_) / static_cast<double>(decisions_)
                        : 0.0;
    if (cot_window_ > 0) {
        out.window_cot_share = recent_.empty()
                                   ? 0.0
                                   : static_cast<double>(recent_escalated_) /
                                         static_cast<double>(recent_.size());
    }
    return out;
}

} // namespace ninfer::serve
