// Host unit tests for AnyJev L0 debiasing math (decision_l0) and thread-safe sliding-window CoT
// escalation budgeting (decision_budget).

#include "serve/decision_budget.h"
#include "serve/decision_l0.h"
#include "serve/systemone.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer::serve;

int failures = 0;

void expect(bool condition, const std::string& label) {
    if (condition) { return; }
    std::cerr << "FAIL: " << label << '\n';
    ++failures;
}

bool close_to(double a, double b, double tol = 1e-9) { return std::abs(a - b) <= tol; }

std::vector<double> softmax(std::span<const double> logits) {
    const double top = *std::max_element(logits.begin(), logits.end());
    std::vector<double> out(logits.size(), 0.0);
    double total = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        out[i] = std::exp(logits[i] - top);
        total += out[i];
    }
    for (double& value : out) { value /= total; }
    return out;
}

void test_l0_analytic_position_bias_cancellation() {
    // True content logits c_i plus arbitrary strong additive position bias b_j:
    // logit(option i shown at position j) = c_i + b_j.
    // Over all K cyclic shifts, logmean recovers softmax(c) analytically!
    const std::vector<double> content = {0.4, 1.7, -0.3, 0.9, -1.1};
    const std::vector<double> pos_bias = {2.5, -1.4, 0.8, -0.9, 1.3};
    const std::vector<double> expected = softmax(content);
    const auto perms                   = l0_cyclic_shifts(content.size());
    expect(perms.size() == 5, "5 options yield 5 cyclic shifts");

    std::vector<std::vector<double>> p_by_perm;
    p_by_perm.reserve(perms.size());
    for (const auto& perm : perms) {
        std::vector<double> logits(perm.size());
        for (std::size_t j = 0; j < perm.size(); ++j) {
            logits[j] = content[perm[j]] + pos_bias[j];
        }
        p_by_perm.push_back(softmax(logits));
    }

    // Raw shift 0 is corrupted by the huge +2.5 bias on position 0 (picks option 0 instead of 1).
    const std::size_t raw_winner = static_cast<std::size_t>(
        std::max_element(p_by_perm[0].begin(), p_by_perm[0].end()) - p_by_perm[0].begin());
    expect(raw_winner == 0, "synthetic position bias corrupts raw argmax");
    expect(l0_flip_rate(p_by_perm, perms) > 0.5, "flip rate detects strong position bias");

    const std::vector<double> debiased = l0_marginalize(p_by_perm, perms, L0Combine::LogMean);
    expect(debiased.size() == expected.size(), "marginalized vector keeps K entries");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        expect(close_to(debiased[i], expected[i], 1e-10),
               "logmean cancels additive logit position bias exactly at option " +
                   std::to_string(i));
    }

    // Mean combine also stays normalized and selects the true winner.
    const std::vector<double> mean_comb = l0_marginalize(p_by_perm, perms, L0Combine::Mean);
    const double mean_sum               = std::accumulate(mean_comb.begin(), mean_comb.end(), 0.0);
    expect(close_to(mean_sum, 1.0, 1e-12), "mean combine sums to 1");
    expect(mean_comb[1] > mean_comb[0], "mean combine also restores the true winner");
}

void test_l0_canonical_order_invariance() {
    // Listing the same option set in two completely different orders produces the exact same
    // prompts and probabilities, even when capped at max_permutations = 2!
    const std::vector<std::string> order_a = {"shipping", "billing", "returns", "fraud"};
    const std::vector<std::string> order_b = {"fraud", "returns", "shipping", "billing"};
    // Map option text -> true content score; add arbitrary position + neighbor bias depending ONLY
    // on the shown text sequence.
    const auto score_shown = [](const std::vector<std::string>& shown) {
        std::vector<double> logits(shown.size(), 0.0);
        for (std::size_t j = 0; j < shown.size(); ++j) {
            const double content = shown[j] == "billing"   ? 1.2
                                   : shown[j] == "returns" ? 0.8
                                   : shown[j] == "fraud"   ? 0.2
                                                           : -0.4;
            const double pos     = 0.5 * static_cast<double>(j);
            const double neigh   = j > 0 ? 0.1 * static_cast<double>(shown[j - 1].size()) : 0.0;
            logits[j]            = content + pos + neigh;
        }
        return softmax(logits);
    };

    const auto eval = [&](const std::vector<std::string>& opts) {
        const auto perms = l0_canonical_shifts(opts, 2);
        std::vector<std::vector<double>> p_by_perm;
        for (const auto& perm : perms) {
            std::vector<std::string> shown;
            for (const std::size_t idx : perm) { shown.push_back(opts[idx]); }
            p_by_perm.push_back(score_shown(shown));
        }
        return l0_marginalize(p_by_perm, perms, L0Combine::LogMean);
    };

    const std::vector<double> pa = eval(order_a);
    const std::vector<double> pb = eval(order_b);
    for (std::size_t ia = 0; ia < order_a.size(); ++ia) {
        const std::size_t ib = static_cast<std::size_t>(
            std::find(order_b.begin(), order_b.end(), order_a[ia]) - order_b.begin());
        expect(close_to(pa[ia], pb[ib], 1e-12),
               "canonical_order gives identical probabilities regardless of input order for " +
                   order_a[ia]);
    }
}

void test_l0_spread_order_and_adaptive_stopping() {
    expect(l0_spread_order(1) == std::vector<std::size_t>({0}), "spread_order(1)");
    expect(l0_spread_order(4) == std::vector<std::size_t>({0, 2, 1, 3}), "spread_order(4)");
    expect(l0_spread_order(8) == std::vector<std::size_t>({0, 4, 2, 6, 1, 3, 5, 7}),
           "spread_order(8)");
    for (const std::size_t k : {std::size_t{3}, std::size_t{5}, std::size_t{10}, std::size_t{20},
                                std::size_t{27}}) {
        const auto order = l0_spread_order(k);
        expect(order.size() == k && order.front() == 0,
               "spread_order(" + std::to_string(k) + ") starts at 0 with length K");
        std::vector<std::size_t> sorted = order;
        std::sort(sorted.begin(), sorted.end());
        std::vector<std::size_t> ref(k);
        std::iota(ref.begin(), ref.end(), std::size_t{0});
        expect(sorted == ref,
               "spread_order(" + std::to_string(k) + ") is a bijection over 0..K-1");
    }

    // Log-odds margin and wave-2 stopping check.
    expect(std::isinf(l0_log_margin(std::vector<double>{1.0})),
           "singleton distribution has +inf log_margin");
    expect(close_to(l0_log_margin(std::vector<double>{0.5, 0.5}), 0.0, 1e-12),
           "exact tie has log_margin == 0");
    const std::vector<double> clear = {0.9999, 0.00005, 0.00005};
    expect(l0_log_margin(clear) >= kDefaultL0AdaptiveMargin,
           "clear leader clears DEFAULT_LOG_MARGIN (8.5)");
    const std::vector<double> close_race = {0.55, 0.40, 0.05};
    expect(l0_log_margin(close_race) < kDefaultL0AdaptiveMargin,
           "close race stays below DEFAULT_LOG_MARGIN (8.5)");

    // Simulate wave-2 stopping over K=8 shifts.
    const auto simulate_shifts = [](const std::vector<double>& true_logits) {
        const auto perms = l0_cyclic_shifts(true_logits.size());
        const auto order = l0_spread_order(perms.size());
        std::vector<std::vector<double>> seen_p;
        std::vector<std::vector<std::size_t>> seen_perms;
        for (std::size_t start = 0; start < order.size(); start += kDefaultL0AdaptiveWave) {
            if (start >= kDefaultL0AdaptiveMinShifts) {
                const auto marg = l0_marginalize(seen_p, seen_perms, L0Combine::LogMean);
                if (l0_log_margin(marg) >= kDefaultL0AdaptiveMargin) { break; }
            }
            const std::size_t end = std::min(start + kDefaultL0AdaptiveWave, order.size());
            for (std::size_t pos = start; pos < end; ++pos) {
                const auto& perm = perms[order[pos]];
                std::vector<double> logits(perm.size());
                for (std::size_t j = 0; j < perm.size(); ++j) { logits[j] = true_logits[perm[j]]; }
                seen_p.push_back(softmax(logits));
                seen_perms.push_back(perm);
            }
        }
        return seen_p.size();
    };
    expect(simulate_shifts({12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}) == 2,
           "wave-2 adaptive stopping halts clear winner after 2 shifts");
    expect(simulate_shifts({1.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}) == 8,
           "wave-2 adaptive stopping reads all 8 shifts on an ambiguous race");
}

void test_l0_priors_and_combine_answers() {
    const auto probes = l0_content_free_probes();
    expect(probes[0] == "N/A" && probes[1].empty() && probes[2] == "[MASK]",
           "default content-free probes match AnyJev");

    // Prior correction: if raw distribution equals prior, corrected becomes uniform.
    const std::vector<std::vector<double>> cf = {{0.8, 0.2}, {0.6, 0.4}, {0.7, 0.3}};
    const std::vector<double> prior           = l0_mean_prior(cf);
    expect(close_to(prior[0], 0.7, 1e-12) && close_to(prior[1], 0.3, 1e-12),
           "l0_mean_prior averages probe distributions");
    const std::vector<double> flat = l0_apply_prior(prior, prior, 1.0);
    expect(close_to(flat[0], 0.5, 1e-12) && close_to(flat[1], 0.5, 1e-12),
           "strength=1 prior correction flattens a prior-matching readout");
    const std::vector<double> unchanged = l0_apply_prior(prior, prior, 0.0);
    expect(close_to(unchanged[0], 0.7, 1e-12), "strength=0 leaves probabilities untouched");

    // Partial strength (0.75, default batch prior).
    L0Options batch_opts;
    batch_opts.prior = DecisionPrior::Batch;
    expect(close_to(l0_effective_prior_strength(batch_opts), 0.75, 1e-12),
           "default batch prior strength is 0.75");
    const std::vector<double> partial = l0_apply_prior(prior, prior, 0.75);
    expect(partial[0] > 0.5 && partial[0] < 0.7,
           "strength=0.75 pulls partway toward uniform without overcorrecting");

    // l0_permuted_question + l0_combine_answers diagnostics.
    DecisionQuestion q;
    q.type         = DecisionType::Choice;
    q.instructions = "Pick";
    q.options      = {{.value = RequestJson("a"), .text = "a"},
                      {.value = RequestJson("b"), .text = "b"}};
    const auto perms      = l0_cyclic_shifts(2);
    const auto shifted_q1 = l0_permuted_question(q, perms[1]);
    expect(shifted_q1.options[0].text == "b" && shifted_q1.options[1].text == "a",
           "l0_permuted_question reorders options by perm");
    std::vector<DecisionAnswer> shift_ans(2);
    shift_ans[0] = {.probabilities = {0.8, 0.2}, .label_mass = 0.9, .argmax_is_label = true};
    shift_ans[1] = {.probabilities = {0.8, 0.2}, .label_mass = 0.95, .argmax_is_label = true};
    L0Options opts;
    opts.prior = DecisionPrior::ContentFree;
    const std::vector<std::vector<double>> priors = {{0.8, 0.2}, {0.8, 0.2}};
    const DecisionAnswer combined =
        l0_combine_answers(shift_ans, perms, opts, 2, priors, "content_free");
    expect(combined.l0.has_value() && combined.l0->shifts_used == 2 &&
               combined.l0->permutations_total == 2 &&
               close_to(combined.l0->order_flip_raw, 1.0, 1e-12) &&
               combined.l0->prior_method == "content_free" &&
               close_to(combined.l0->prior_strength, 1.0, 1e-12) &&
               close_to(combined.probabilities[0], 0.5, 1e-9) &&
               close_to(combined.label_mass, 0.925, 1e-12),
           "l0_combine_answers records flip rates, prior diagnostics, and mean label_mass");
}

void test_cot_budget_cold_start_and_window() {
    // Invalid cap rejected.
    for (const double bad : {-0.01, 1.01, std::numeric_limits<double>::quiet_NaN()}) {
        bool threw = false;
        try {
            DecisionCoTBudget b(bad, 100);
        } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "DecisionCoTBudget rejects invalid max_cot_share");
    }

    // Uncapped budget still records stats accurately.
    {
        DecisionCoTBudget uncapped(std::nullopt, 100);
        const auto c = uncapped.reserve(4, std::array<std::size_t, 3>{2, 0, 3});
        expect(c == std::vector<std::size_t>({2, 0, 3}),
               "uncapped budget allows every requested escalation in order");
        const auto st = uncapped.stats();
        expect(st.decisions == 4 && st.escalated == 3 && close_to(st.cot_share, 0.75) &&
                   st.window_cot_share && close_to(*st.window_cot_share, 0.75),
               "uncapped budget tracks decisions, escalated, cot_share, and window_cot_share");
    }

    // Cold-start ceil rounding matching AnyJev tacit.py: 20% cap over window 1000.
    {
        DecisionCoTBudget cap(0.2, 1000);
        std::size_t total_esc = 0;
        for (int i = 0; i < 100; ++i) {
            const auto chosen = cap.reserve(1, std::array<std::size_t, 1>{0});
            if (i == 0) { expect(chosen.size() == 1, "cold-start first item escalates (ceil)"); }
            if (i >= 1 && i <= 4) {
                expect(chosen.empty(), "items 2..5 blocked while 1/n >= 0.2");
            }
            if (i == 5) { expect(chosen.size() == 1, "item 6 escalates (ceil(0.2*6)=2)"); }
            total_esc += chosen.size();
        }
        expect(total_esc == 20, "100 sequential requests at 0.2 cap escalate exactly 20");
    }

    // Zero cap denies all; full cap allows all.
    {
        DecisionCoTBudget zero(0.0, 50);
        expect(zero.reserve(10, std::array<std::size_t, 2>{0, 1}).empty(),
               "max_cot_share=0 denies all escalations");
        DecisionCoTBudget full(1.0, 50);
        expect(full.reserve(5, std::array<std::size_t, 5>{4, 3, 2, 1, 0}).size() == 5,
               "max_cot_share=1 allows all escalations");
    }

    // Burst-after-quiet-run: quiet period before the sliding window MUST NOT bank bursts!
    {
        DecisionCoTBudget windowed(0.2, 10);
        for (int i = 0; i < 50; ++i) {
            (void)windowed.reserve(1, {}); // 50 quiet non-escalated decisions
        }
        // Now a burst of 10 hard decisions arrives (all want escalation, sorted lowest-margin
        // first): sliding window caps the burst at ceil(0.2 * 10) = 2, NOT 0.2 * 60 = 12!
        std::vector<std::size_t> want = {7, 2, 9, 0, 4, 1, 3, 5, 6, 8};
        const auto chosen             = windowed.reserve(10, want);
        expect(chosen == std::vector<std::size_t>({7, 2}),
               "burst after quiet run capped to sliding window (2 of 10) preserving lowest-margin order");
        const auto st = windowed.stats();
        expect(st.decisions == 60 && st.escalated == 2 && st.window_cot_share &&
                   close_to(*st.window_cot_share, 0.2),
               "window_cot_share reflects recent 10 decisions (0.2) not cumulative 2/60");
    }

    // cot_window = 0 means all-time cumulative cap, omitting window_cot_share from stats.
    {
        DecisionCoTBudget all_time(0.2, 0);
        (void)all_time.reserve(20, {});
        const auto chosen = all_time.reserve(5, std::array<std::size_t, 5>{0, 1, 2, 3, 4});
        expect(chosen.size() == 5 && !all_time.stats().window_cot_share.has_value(),
               "cot_window=0 counts all-time share and omits window_cot_share");
    }
}

void test_cot_budget_concurrent_threads() {
    constexpr int kThreads        = 8;
    constexpr int kItersPerThread = 250;
    constexpr std::size_t kWindow = 100;
    constexpr double kShare       = 0.2;
    DecisionCoTBudget budget(kShare, kWindow);
    std::atomic<std::uint64_t> escalated_total{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&] {
            const std::array<std::size_t, 1> want{0};
            for (int i = 0; i < kItersPerThread; ++i) {
                const auto chosen = budget.reserve(1, want);
                escalated_total.fetch_add(chosen.size(), std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : threads) { th.join(); }
    const auto st = budget.stats();
    expect(st.decisions == static_cast<std::uint64_t>(kThreads * kItersPerThread),
           "8-thread concurrent reserve records every decision");
    expect(st.escalated == escalated_total.load(),
           "8-thread concurrent reserve matches sum of returned reservations");
    expect(st.window_cot_share && *st.window_cot_share <= kShare + 1e-9,
           "8-thread concurrent window_cot_share never exceeds max_cot_share");
    expect(st.cot_share <= kShare + 0.01,
           "8-thread concurrent overall cot_share stays within cap");
}

} // namespace

int main() {
    try {
        test_l0_analytic_position_bias_cancellation();
        test_l0_canonical_order_invariance();
        test_l0_spread_order_and_adaptive_stopping();
        test_l0_priors_and_combine_answers();
        test_cot_budget_cold_start_and_window();
        test_cot_budget_concurrent_threads();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "decision_l0_budget: ok\n";
    return 0;
}
