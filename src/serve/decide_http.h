#pragma once

// Isolated AnyJev compatibility layer: POST /v1/decide (single item or {"items": [...]} batch,
// grouped by (state, media) to maximize prefix reuse in Engine::submit_branches) and GET /v1/stats.

#include "serve/decision_budget.h"
#include "serve/decision_l0.h"
#include "serve/request.h"
#include "serve/request_json.h"
#include "serve/systemone.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::serve {

struct DecideItem {
    std::string model;
    std::string state;
    std::string instructions;
    std::vector<ContentPart> media;
    DecisionQuestion question;
    int first_level                    = 1;
    DecisionDebias debias              = DecisionDebias::None;
    L0Options l0;
    bool adaptive                      = false;
    double tau                         = 0.5;
    std::uint32_t reasoning_budget     = kDefaultDecisionReasoningBudget;
    DecisionThinkingMode thinking_mode = DecisionThinkingMode::Skip;
    std::optional<RequestedReasoningEffort> reasoning_effort;
};

struct DecideBatchRequest {
    bool is_batch = false;
    std::vector<DecideItem> items;
};

// A prefix-sharing execution group: items sharing identical (model, state, instructions, media,
// thinking_mode, reasoning_effort, debias, l0 config, first_level) execute in one
// HttpServer::execute_decisions(...) call so Engine::submit_branches shares their common prefix.
struct DecideGroup {
    std::vector<std::size_t> item_indices;
};

// Parses a POST /v1/decide body (single item or {"items": [...]}) strictly.
[[nodiscard]] DecideBatchRequest parse_decide_request(const RequestJson& body);

// Groups batch items by shared prefix & execution configuration, preserving first-seen order.
[[nodiscard]] std::vector<DecideGroup> group_decide_items(const DecideBatchRequest& request);

// Applies AnyJev batch prior correction across items in a multi-item batch that request
// `prior == DecisionPrior::Batch` and share identical question schema (type + option texts) once
// the schema count reaches `min_prior_n` (default 8).
void apply_decide_batch_prior(const DecideBatchRequest& request,
                              std::vector<DecisionAnswer>& answers);

// Serializes the POST /v1/decide JSON response (one object for single item, {"decisions": [...]}
// for a batch).
[[nodiscard]] std::string make_decide_response(const DecideBatchRequest& request,
                                               std::span<const DecisionAnswer> answers);

// Serializes the GET /v1/stats JSON response matching AnyJev's tacit.stats schema.
[[nodiscard]] std::string make_decision_stats_response(const DecisionBudgetStats& stats);

} // namespace ninfer::serve
