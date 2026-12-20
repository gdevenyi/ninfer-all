#include "serve/decide_http.h"
#include "serve/http_server.h"
#include "serve/http_transport.h"
#include "serve/request_validation.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {

namespace {

using Json    = RequestJson;
using OutJson = nlohmann::ordered_json;

[[noreturn]] void not_implemented(const std::string& message, const std::string& param) {
    ApiError error;
    error.status  = 501;
    error.type    = "not_implemented_error";
    error.param   = param;
    error.message = message;
    throw ApiException(std::move(error));
}

bool present(const Json& object, const char* key) {
    return object.contains(key) && !object.at(key).is_null();
}

void refuse_unknown(const Json& object, std::initializer_list<const char*> known,
                    const std::string& scope) {
    for (const auto& [key, value] : object.items()) {
        if (std::find_if(known.begin(), known.end(),
                         [&key](const char* name) { return key == name; }) == known.end()) {
            bad_request("unknown field " + scope + key, scope + key);
        }
    }
}

std::string json_text(const Json& value) {
    return value.is_string() ? value.get<std::string>() : value.dump();
}

ContentPart parse_media_entry(const Json& value, const std::string& param) {
    if (!value.is_string()) { bad_request(param + " must be a data URL or HTTP(S) URL", param); }
    const std::string& url = value.get_ref<const std::string&>();
    ContentPart part;
    if (url.starts_with("http://") || url.starts_with("https://")) {
        part.kind         = ContentKind::Image;
        part.type_raw     = "image_url";
        part.source.kind  = ninfer::product::media_acquire::SourceKind::Url;
        part.source.value = url;
        return part;
    }
    if (url.starts_with("data:image/")) {
        part.kind     = ContentKind::Image;
        part.type_raw = "image_url";
    } else if (url.starts_with("data:video/")) {
        part.kind     = ContentKind::Video;
        part.type_raw = "video_url";
    } else if (url.starts_with("data:audio/")) {
        not_implemented("audio is not supported: decisions read text, images and video", param);
    } else {
        bad_request(param + " must be an image or video data URL or HTTP(S) URL", param);
    }
    part.source.kind  = ninfer::product::media_acquire::SourceKind::Data;
    part.source.value = url;
    return part;
}

void parse_shared_settings(const Json& object, DecideItem& target, const std::string& scope) {
    if (present(object, "audio")) {
        not_implemented("audio is not supported: decisions read text, images and video",
                        scope + "audio");
    }
    if (present(object, "videos")) {
        not_implemented("videos are not supported via videos field: pass data:video/... in images",
                        scope + "videos");
    }
    if (present(object, "model")) {
        if (!object.at("model").is_string()) {
            bad_request(scope + "model must be a string", scope + "model");
        }
        target.model = object.at("model").get<std::string>();
    }
    if (present(object, "instructions")) {
        target.instructions = json_text(object.at("instructions"));
    }
    if (present(object, "first_level")) {
        const Json& val = object.at("first_level");
        if (!val.is_number_integer() || val.is_boolean() ||
            (val.get<std::int64_t>() != 0 && val.get<std::int64_t>() != 1)) {
            bad_request(scope + "first_level must be 0 or 1", scope + "first_level");
        }
        target.first_level = static_cast<int>(val.get<std::int64_t>());
    }
    if (present(object, "level")) {
        const Json& val = object.at("level");
        if (!val.is_string()) {
            bad_request(scope + "level must be raw, L0 or tacit", scope + "level");
        }
        const std::string& level = val.get_ref<const std::string&>();
        if (level == "raw" || level == "tacit") {
            target.debias = DecisionDebias::None;
        } else if (level == "L0" || level == "l0") {
            target.debias = DecisionDebias::L0;
        } else {
            bad_request(scope + "level must be raw, L0 or tacit", scope + "level");
        }
    }
    if (present(object, "debias")) {
        const Json& val = object.at("debias");
        if (!val.is_string()) {
            bad_request(scope + "debias must be none, runoff or l0", scope + "debias");
        }
        const std::string& d = val.get_ref<const std::string&>();
        if (d == "none") {
            target.debias = DecisionDebias::None;
        } else if (d == "runoff") {
            target.debias = DecisionDebias::Runoff;
        } else if (d == "l0" || d == "L0") {
            target.debias = DecisionDebias::L0;
        } else {
            bad_request(scope + "debias must be none, runoff or l0", scope + "debias");
        }
    }
    if (present(object, "adaptive")) {
        if (!object.at("adaptive").is_boolean()) {
            bad_request(scope + "adaptive must be a boolean", scope + "adaptive");
        }
        target.adaptive = object.at("adaptive").get<bool>();
    }
    if (present(object, "tau")) {
        const Json& val = object.at("tau");
        if (!val.is_number() || val.is_boolean()) {
            bad_request(scope + "tau must be a non-negative number", scope + "tau");
        }
        const double tau = val.get<double>();
        if (!std::isfinite(tau) || tau < 0.0) {
            bad_request(scope + "tau must be non-negative", scope + "tau");
        }
        target.tau = tau;
    }
    if (present(object, "reasoning_budget")) {
        const Json& val = object.at("reasoning_budget");
        if (!val.is_number_integer() || val.is_boolean() || val.get<std::int64_t>() < 1 ||
            val.get<std::int64_t>() > static_cast<std::int64_t>(kMaximumDecisionReasoningBudget)) {
            bad_request(scope + "reasoning_budget must be between 1 and " +
                            std::to_string(kMaximumDecisionReasoningBudget),
                        scope + "reasoning_budget");
        }
        target.reasoning_budget = static_cast<std::uint32_t>(val.get<std::int64_t>());
    }
    if (present(object, "thinking_mode")) {
        const Json& val = object.at("thinking_mode");
        if (!val.is_string()) {
            bad_request(scope + "thinking_mode must be skip or low", scope + "thinking_mode");
        }
        const std::string& mode = val.get_ref<const std::string&>();
        if (mode == "skip") {
            target.thinking_mode = DecisionThinkingMode::Skip;
        } else if (mode == "low") {
            target.thinking_mode = DecisionThinkingMode::Low;
        } else {
            bad_request(scope + "thinking_mode must be skip or low", scope + "thinking_mode");
        }
    }
    if (present(object, "reasoning_effort")) {
        const Json& val = object.at("reasoning_effort");
        if (!val.is_string()) {
            bad_request(scope + "reasoning_effort must be a string", scope + "reasoning_effort");
        }
        const auto parsed = parse_requested_reasoning_effort(val.get_ref<const std::string&>());
        if (!parsed || *parsed == RequestedReasoningEffort::None) {
            bad_request(scope + "reasoning_effort must be minimal, low, medium, high, xhigh or max",
                        scope + "reasoning_effort");
        }
        target.reasoning_effort = parsed;
    }
    if (present(object, "canonical_order")) {
        if (!object.at("canonical_order").is_boolean()) {
            bad_request(scope + "canonical_order must be a boolean", scope + "canonical_order");
        }
        target.l0.canonical_order = object.at("canonical_order").get<bool>();
    }
    if (present(object, "max_permutations")) {
        const Json& val = object.at("max_permutations");
        if (!val.is_number_integer() || val.is_boolean() || val.get<std::int64_t>() < 1 ||
            val.get<std::int64_t>() > static_cast<std::int64_t>(kMaximumDecisionOptions)) {
            bad_request(scope + "max_permutations must be between 1 and " +
                            std::to_string(kMaximumDecisionOptions),
                        scope + "max_permutations");
        }
        target.l0.max_permutations = static_cast<std::size_t>(val.get<std::int64_t>());
    }
    if (present(object, "combine")) {
        const Json& val = object.at("combine");
        if (!val.is_string()) {
            bad_request(scope + "combine must be logmean or mean", scope + "combine");
        }
        const std::string& c = val.get_ref<const std::string&>();
        if (c == "logmean") {
            target.l0.combine = L0Combine::LogMean;
        } else if (c == "mean") {
            target.l0.combine = L0Combine::Mean;
        } else {
            bad_request(scope + "combine must be logmean or mean", scope + "combine");
        }
    }
    if (present(object, "prior")) {
        const Json& val = object.at("prior");
        if (!val.is_string()) {
            bad_request(scope + "prior must be none, content_free or batch", scope + "prior");
        }
        const std::string& p = val.get_ref<const std::string&>();
        if (p == "none") {
            target.l0.prior = DecisionPrior::None;
        } else if (p == "content_free") {
            target.l0.prior = DecisionPrior::ContentFree;
        } else if (p == "batch") {
            target.l0.prior = DecisionPrior::Batch;
        } else {
            bad_request(scope + "prior must be none, content_free or batch", scope + "prior");
        }
    }
    if (present(object, "prior_strength")) {
        const Json& val = object.at("prior_strength");
        if (!val.is_number() || val.is_boolean()) {
            bad_request(scope + "prior_strength must be between 0 and 1", scope + "prior_strength");
        }
        const double s = val.get<double>();
        if (!std::isfinite(s) || s < 0.0 || s > 1.0) {
            bad_request(scope + "prior_strength must be between 0 and 1", scope + "prior_strength");
        }
        target.l0.prior_strength = s;
    }
    if (present(object, "adaptive_shifts")) {
        if (!object.at("adaptive_shifts").is_boolean()) {
            bad_request(scope + "adaptive_shifts must be a boolean", scope + "adaptive_shifts");
        }
        target.l0.adaptive_shifts = object.at("adaptive_shifts").get<bool>();
    }
    if (present(object, "adaptive_wave")) {
        const Json& val = object.at("adaptive_wave");
        if (!val.is_number_integer() || val.is_boolean() || val.get<std::int64_t>() < 1 ||
            val.get<std::int64_t>() > static_cast<std::int64_t>(kMaximumDecisionOptions)) {
            bad_request(scope + "adaptive_wave must be between 1 and " +
                            std::to_string(kMaximumDecisionOptions),
                        scope + "adaptive_wave");
        }
        target.l0.adaptive_wave = static_cast<std::size_t>(val.get<std::int64_t>());
    }
    if (present(object, "adaptive_min_shifts")) {
        const Json& val = object.at("adaptive_min_shifts");
        if (!val.is_number_integer() || val.is_boolean() || val.get<std::int64_t>() < 1 ||
            val.get<std::int64_t>() > static_cast<std::int64_t>(kMaximumDecisionOptions)) {
            bad_request(scope + "adaptive_min_shifts must be between 1 and " +
                            std::to_string(kMaximumDecisionOptions),
                        scope + "adaptive_min_shifts");
        }
        target.l0.adaptive_min_shifts = static_cast<std::size_t>(val.get<std::int64_t>());
    }
    if (present(object, "adaptive_margin")) {
        const Json& val = object.at("adaptive_margin");
        if (!val.is_number() || val.is_boolean()) {
            bad_request(scope + "adaptive_margin must be non-negative", scope + "adaptive_margin");
        }
        const double m = val.get<double>();
        if (!std::isfinite(m) || m < 0.0) {
            bad_request(scope + "adaptive_margin must be non-negative", scope + "adaptive_margin");
        }
        target.l0.adaptive_margin = m;
    }
}

DecideItem parse_single_item(const Json& obj, const DecideItem& defaults,
                             const std::string& scope) {
    if (!obj.is_object()) { bad_request(scope + "must be a JSON object", scope); }
    refuse_unknown(obj,
                   {"model", "state", "question", "options", "kind", "first_level", "level",
                    "debias", "adaptive", "tau", "reasoning_budget", "thinking_mode",
                    "reasoning_effort", "images", "instructions", "canonical_order",
                    "max_permutations", "combine", "prior", "prior_strength", "adaptive_shifts",
                    "adaptive_wave", "adaptive_min_shifts", "adaptive_margin", "audio", "videos"},
                   scope);
    DecideItem item = defaults;
    parse_shared_settings(obj, item, scope);
    if (present(obj, "images")) {
        const Json& imgs = obj.at("images");
        if (!imgs.is_array()) {
            bad_request(scope + "images must be an array of media sources", scope + "images");
        }
        item.media.clear();
        for (std::size_t i = 0; i < imgs.size(); ++i) {
            item.media.push_back(
                parse_media_entry(imgs[i], scope + "images[" + std::to_string(i) + "]"));
        }
    }
    if (present(obj, "state")) { item.state = json_text(obj.at("state")); }
    if (!present(obj, "question")) {
        bad_request(scope + "question is required", scope + "question");
    }
    item.question.instructions = json_text(obj.at("question"));
    if (item.question.instructions.empty()) {
        bad_request(scope + "question must not be empty", scope + "question");
    }
    std::string kind = "choice";
    if (present(obj, "kind")) {
        if (!obj.at("kind").is_string()) {
            bad_request(scope + "kind must be choice, yes_no, noul or score", scope + "kind");
        }
        kind = obj.at("kind").get<std::string>();
    }
    if (kind == "yes_no" || kind == "noul") {
        item.question.type    = DecisionType::Noul;
        item.question.options = {{.value = Json("yes"), .text = "yes"},
                                 {.value = Json("no"), .text = "no"}};
    } else if (kind == "choice" || kind == "score") {
        item.question.type = kind == "score" ? DecisionType::Score : DecisionType::Choice;
        if (!present(obj, "options") || !obj.at("options").is_array()) {
            bad_request(scope + "options must be an array of at least 2 distinct labels",
                        scope + "options");
        }
        const Json& opts    = obj.at("options");
        const std::size_t n = opts.size();
        if (item.question.type == DecisionType::Choice &&
            (n < 2 || n > kMaximumDecisionOptions)) {
            bad_request(scope + "options must contain 2 to " +
                            std::to_string(kMaximumDecisionOptions) + " entries",
                        scope + "options");
        }
        if (item.question.type == DecisionType::Score) {
            const std::size_t max_levels = item.first_level == 1 ? 9 : kMaximumDecisionLevels;
            if (n < 2 || n > max_levels) {
                bad_request(scope + "options for score must contain 2 to " +
                                std::to_string(max_levels) + " levels",
                            scope + "options");
            }
        }
        std::set<std::string> seen;
        item.question.options.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            const std::string label = json_text(opts[i]);
            if (label.empty()) {
                bad_request(scope + "options[" + std::to_string(i) + "] must not be empty",
                            scope + "options[" + std::to_string(i) + "]");
            }
            if (!seen.insert(label).second) {
                bad_request(scope + "options must be distinct",
                            scope + "options[" + std::to_string(i) + "]");
            }
            item.question.options.push_back(
                DecisionOption{.value = Json(label), .text = label, .description = std::nullopt});
        }
    } else {
        bad_request(scope + "kind must be choice, yes_no, noul or score", scope + "kind");
    }
    return item;
}

std::string group_key_of(const DecideItem& item) {
    OutJson key = {
        {"model", item.model},
        {"state", item.state},
        {"instructions", item.instructions},
        {"first_level", item.first_level},
        {"thinking_mode", static_cast<int>(item.thinking_mode)},
        {"reasoning_effort", item.reasoning_effort ? static_cast<int>(*item.reasoning_effort) : -1},
        {"debias", static_cast<int>(item.debias)},
        {"canonical_order", item.l0.canonical_order},
        {"max_permutations", item.l0.max_permutations ? static_cast<int>(*item.l0.max_permutations) : -1},
        {"combine", static_cast<int>(item.l0.combine)},
        {"prior", static_cast<int>(item.l0.prior)},
        {"prior_strength", item.l0.prior_strength ? *item.l0.prior_strength : -1.0},
        {"adaptive_shifts", item.l0.adaptive_shifts},
        {"adaptive_wave", item.l0.adaptive_wave},
        {"adaptive_min_shifts", item.l0.adaptive_min_shifts},
        {"adaptive_margin", item.l0.adaptive_margin},
    };
    OutJson media = OutJson::array();
    for (const ContentPart& part : item.media) {
        media.push_back({static_cast<int>(part.kind), static_cast<int>(part.source.kind),
                         part.source.value});
    }
    key["media"] = std::move(media);
    return key.dump();
}

std::string schema_key_of(const DecideItem& item) {
    OutJson key = {{"type", static_cast<int>(item.question.type)},
                   {"instructions", item.question.instructions},
                   {"first_level", item.first_level}};
    OutJson opts = OutJson::array();
    for (const DecisionOption& opt : item.question.options) { opts.push_back(opt.text); }
    key["options"] = std::move(opts);
    return key.dump();
}

OutJson serialize_single_pass(const DecideItem& item, std::span<const double> probs,
                              const char* route) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < probs.size(); ++i) {
        if (probs[i] > probs[best]) { best = i; }
    }
    OutJson prob_map = OutJson::object();
    for (std::size_t i = 0; i < item.question.options.size() && i < probs.size(); ++i) {
        prob_map[item.question.options[i].text] = probs[i];
    }
    const double lm = l0_log_margin(probs);
    OutJson entry   = {{"answer", item.question.options.at(best).text},
                       {"index", best},
                       {"probs", std::move(prob_map)},
                       {"margin", std::isfinite(lm) ? OutJson(lm) : OutJson(nullptr)},
                       {"route", route}};
    if (item.question.type == DecisionType::Score) {
        const int base = item.first_level == 1 && item.question.options.size() <= 9 ? 1 : 0;
        double score   = 0.0;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            score += probs[i] * static_cast<double>(static_cast<int>(i) + base);
        }
        entry["score"] = score;
    }
    return entry;
}

OutJson serialize_decide_item(const DecideItem& item, const DecisionAnswer& answer) {
    const char* route = answer.reasoned ? "cot" : "one_forward";
    OutJson entry     = serialize_single_pass(item, answer.probabilities, route);
    if (answer.reasoned) {
        entry["reasoning_tokens"] = answer.reasoning_tokens;
        if (!answer.one_pass_probabilities.empty()) {
            entry["first_pass"] =
                serialize_single_pass(item, answer.one_pass_probabilities, "one_forward");
        }
    }
    OutJson diag = {{"label_mass", answer.label_mass},
                    {"argmax_is_label", answer.argmax_is_label},
                    {"readout", answer.exact ? "exact" : "top_k"}};
    if (answer.l0) {
        diag["l0"] = {{"shifts_used", answer.l0->shifts_used},
                      {"permutations_total", answer.l0->permutations_total},
                      {"order_flip_raw", answer.l0->order_flip_raw},
                      {"order_flip_l0", answer.l0->order_flip_l0},
                      {"prior_method", answer.l0->prior_method},
                      {"prior_strength", answer.l0->prior_strength}};
    }
    entry["diagnostics"] = std::move(diag);
    return entry;
}

} // namespace

DecideBatchRequest parse_decide_request(const RequestJson& body) {
    if (!body.is_object()) { bad_request("request body must be a JSON object", ""); }
    DecideBatchRequest out;
    if (body.contains("items")) {
        refuse_unknown(body,
                       {"items", "model", "instructions", "first_level", "level", "debias",
                        "adaptive", "tau", "reasoning_budget", "thinking_mode", "reasoning_effort",
                        "canonical_order", "max_permutations", "combine", "prior",
                        "prior_strength", "adaptive_shifts", "adaptive_wave",
                        "adaptive_min_shifts", "adaptive_margin", "audio", "videos"},
                       "");
        if (!body.at("items").is_array()) { bad_request("items must be an array", "items"); }
        const Json& items = body.at("items");
        if (items.empty() || items.size() > kMaximumDecisionQuestions) {
            bad_request("items must hold 1 to " + std::to_string(kMaximumDecisionQuestions) +
                            " decisions",
                        "items");
        }
        DecideItem defaults;
        parse_shared_settings(body, defaults, "");
        out.is_batch = true;
        out.items.reserve(items.size());
        for (std::size_t i = 0; i < items.size(); ++i) {
            out.items.push_back(
                parse_single_item(items[i], defaults, "items[" + std::to_string(i) + "]."));
        }
    } else {
        DecideItem defaults;
        out.is_batch = false;
        out.items.push_back(parse_single_item(body, defaults, ""));
    }
    return out;
}

std::vector<DecideGroup> group_decide_items(const DecideBatchRequest& request) {
    std::vector<DecideGroup> groups;
    std::map<std::string, std::size_t> key_to_group;
    for (std::size_t i = 0; i < request.items.size(); ++i) {
        const std::string key = group_key_of(request.items[i]);
        auto found            = key_to_group.find(key);
        if (found == key_to_group.end()) {
            const std::size_t g = groups.size();
            key_to_group.emplace(key, g);
            groups.push_back(DecideGroup{.item_indices = {i}});
        } else {
            groups[found->second].item_indices.push_back(i);
        }
    }
    return groups;
}

void apply_decide_batch_prior(const DecideBatchRequest& request,
                              std::vector<DecisionAnswer>& answers) {
    if (request.items.size() != answers.size()) {
        throw std::logic_error("apply_decide_batch_prior: item and answer counts differ");
    }
    std::map<std::string, std::vector<std::size_t>> buckets;
    for (std::size_t i = 0; i < request.items.size(); ++i) {
        if (request.items[i].l0.prior == DecisionPrior::Batch && !answers[i].reasoned) {
            buckets[schema_key_of(request.items[i])].push_back(i);
        }
    }
    for (const auto& [key, indices] : buckets) {
        (void)key;
        const std::size_t min_n = request.items[indices.front()].l0.min_prior_n;
        if (indices.size() < min_n) { continue; }
        std::vector<std::vector<double>> dists;
        dists.reserve(indices.size());
        for (const std::size_t idx : indices) { dists.push_back(answers[idx].probabilities); }
        const std::vector<double> prior = l0_mean_prior(dists);
        for (const std::size_t idx : indices) {
            const double strength = l0_effective_prior_strength(request.items[idx].l0);
            answers[idx].probabilities =
                l0_apply_prior(answers[idx].probabilities, prior, strength);
            double top1 = 0.0, top2 = 0.0;
            for (const double p : answers[idx].probabilities) {
                if (p >= top1) {
                    top2 = top1;
                    top1 = p;
                } else if (p > top2) {
                    top2 = p;
                }
            }
            answers[idx].margin = answers[idx].probabilities.size() >= 2 ? (top1 - top2) : 1.0;
            if (!answers[idx].l0) {
                answers[idx].l0 = L0Diagnostics{.shifts_used        = 1,
                                                .permutations_total = 1,
                                                .order_flip_raw     = 0.0,
                                                .order_flip_l0      = 0.0};
            }
            answers[idx].l0->prior_method   = "batch";
            answers[idx].l0->prior_strength = strength;
        }
    }
}

std::string make_decide_response(const DecideBatchRequest& request,
                                 std::span<const DecisionAnswer> answers) {
    if (answers.size() != request.items.size()) {
        throw std::logic_error("make_decide_response: answers do not match items");
    }
    if (!request.is_batch) {
        return serialize_decide_item(request.items.front(), answers.front()).dump();
    }
    OutJson list = OutJson::array();
    for (std::size_t i = 0; i < request.items.size(); ++i) {
        list.push_back(serialize_decide_item(request.items[i], answers[i]));
    }
    return OutJson{{"decisions", std::move(list)}}.dump();
}

std::string make_decision_stats_response(const DecisionBudgetStats& stats) {
    OutJson out = {{"decisions", stats.decisions},
                   {"escalated", stats.escalated},
                   {"cot_share", stats.cot_share}};
    if (stats.window_cot_share) { out["window_cot_share"] = *stats.window_cot_share; }
    return out.dump();
}

void HttpServer::handle_decision_stats(const httplib::Request&, httplib::Response& res) const {
    res.set_content(make_decision_stats_response(decision_budget_.stats()), "application/json");
}

void HttpServer::handle_decide(const httplib::Request& req, httplib::Response& res) {
    try {
        const RequestJson body             = parse_json_body(req);
        const DecideBatchRequest batch     = parse_decide_request(body);
        const std::vector<DecideGroup> grps = group_decide_items(batch);
        std::vector<DecisionAnswer> answers(batch.items.size());

        struct GroupExec {
            DecisionRequest request;
            ModelRegistry::Lease lease;
            WideLabelStyle wide_style = WideLabelStyle::Digits;
            int input_tokens          = 0;
            int output_tokens         = 0;
        };
        std::vector<GroupExec> execs(grps.size());
        for (std::size_t g = 0; g < grps.size(); ++g) {
            const DecideItem& rep  = batch.items[grps[g].item_indices.front()];
            DecisionRequest& dreq  = execs[g].request;
            dreq.dialect           = DecisionDialect::SystemOne;
            dreq.model             = rep.model;
            dreq.state             = rep.state;
            dreq.instructions      = rep.instructions;
            dreq.media             = rep.media;
            dreq.first_level       = rep.first_level;
            dreq.thinking_mode     = rep.thinking_mode;
            dreq.reasoning_effort  = rep.reasoning_effort;
            dreq.debias            = rep.debias;
            dreq.runoff            = rep.debias == DecisionDebias::Runoff;
            dreq.l0                = rep.l0;
            dreq.reasoning_budget  = rep.reasoning_budget;
            dreq.questions.reserve(grps[g].item_indices.size());
            for (const std::size_t idx : grps[g].item_indices) {
                DecisionQuestion q = batch.items[idx].question;
                q.id               = "item_" + std::to_string(idx);
                dreq.questions.push_back(std::move(q));
            }
            execs[g].lease = lease_model(dreq.model, req);
            dreq.model     = execs[g].lease.model();
            validate_decision_media(dreq, nullptr);
            DecisionExecutionResult part =
                execute_decisions(dreq, nullptr, execs[g].lease, req, "anyjev_decide", false);
            execs[g].wide_style    = part.wide_style;
            execs[g].input_tokens  = part.input_tokens;
            execs[g].output_tokens = part.output_tokens;
            for (std::size_t pos = 0; pos < grps[g].item_indices.size(); ++pos) {
                answers[grps[g].item_indices[pos]] = std::move(part.answers[pos]);
            }
        }

        // Cross-item batch prior correction (n >= min_prior_n, default 8).
        apply_decide_batch_prior(batch, answers);

        // Batch-wide sliding-window CoT escalation reservation: sort all uncertain items across the
        // entire request lowest log-margin first, reserve under decision_budget_ once, then run
        // reasoning per group outside the lock.
        std::vector<std::pair<double, std::size_t>> want;
        for (std::size_t i = 0; i < batch.items.size(); ++i) {
            if (batch.items[i].thinking_mode == DecisionThinkingMode::Skip &&
                batch.items[i].adaptive && !answers[i].reasoned) {
                const double lm = l0_log_margin(answers[i].probabilities);
                if (lm < batch.items[i].tau) { want.emplace_back(lm, i); }
            }
        }
        std::stable_sort(want.begin(), want.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<std::size_t> want_sorted;
        want_sorted.reserve(want.size());
        for (const auto& entry : want) { want_sorted.push_back(entry.second); }
        const std::vector<std::size_t> chosen =
            decision_budget_.reserve(batch.items.size(), want_sorted);
        if (!chosen.empty()) {
            std::vector<bool> picked(batch.items.size(), false);
            for (const std::size_t idx : chosen) { picked[idx] = true; }
            for (std::size_t g = 0; g < grps.size(); ++g) {
                std::vector<std::size_t> local_chosen;
                std::vector<DecisionAnswer> local_answers;
                local_answers.reserve(grps[g].item_indices.size());
                for (std::size_t pos = 0; pos < grps[g].item_indices.size(); ++pos) {
                    const std::size_t idx = grps[g].item_indices[pos];
                    local_answers.push_back(std::move(answers[idx]));
                    if (picked[idx]) { local_chosen.push_back(pos); }
                }
                if (!local_chosen.empty()) {
                    std::uint32_t max_budget = execs[g].request.reasoning_budget;
                    for (const std::size_t pos : local_chosen) {
                        max_budget = std::max(max_budget,
                                              batch.items[grps[g].item_indices[pos]].reasoning_budget);
                    }
                    execs[g].request.reasoning_budget = max_budget;
                    escalate_decisions(execs[g].request, nullptr, execs[g].wide_style, local_chosen,
                                       local_answers, execs[g].lease, req, "anyjev_decide",
                                       execs[g].input_tokens, execs[g].output_tokens);
                }
                for (std::size_t pos = 0; pos < grps[g].item_indices.size(); ++pos) {
                    answers[grps[g].item_indices[pos]] = std::move(local_answers[pos]);
                }
            }
        }
        res.set_content(make_decide_response(batch, answers), "application/json");
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
    } catch (const std::exception& exception) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = exception.what();
        write_openai_error(res, error);
    }
}

} // namespace ninfer::serve
