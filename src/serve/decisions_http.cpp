// HTTP handling of the typed decision endpoints: POST /v1/systemone and POST /v1/decisions, one
// read per question (per label character for a wide choice), plus Runoff and AnyJev L0 debiasing
// and sliding-window-capped adaptive CoT escalation on the served chat model.
#include "ninfer/engine.h"
#include "ninfer/request.h"
#include "serve/decision_l0.h"
#include "serve/http_server.h"
#include "serve/http_transport.h"
#include "serve/openai_chat.h"
#include "serve/request_events.h"
#include "serve/request_validation.h"
#include "serve/systemone.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::serve {

namespace {

bool request_has_media(const DecisionRequest& request, const GenerationRequest* conversation) {
    return !request.media.empty() ||
           (conversation != nullptr && conversation->media_item_count() != 0);
}

std::vector<std::vector<std::size_t>> l0_perms_for(const DecisionQuestion& question,
                                                   const L0Options& options) {
    if (options.canonical_order) {
        std::vector<std::string> texts;
        texts.reserve(question.options.size());
        for (const DecisionOption& opt : question.options) { texts.push_back(opt.text); }
        return l0_canonical_shifts(texts, options.max_permutations);
    }
    return l0_cyclic_shifts(question.options.size(), options.max_permutations);
}

} // namespace

HttpServer::DecisionExecutionResult
HttpServer::execute_decisions(DecisionRequest& request, GenerationRequest* conversation,
                              ModelRegistry::Lease& lease, const httplib::Request& req,
                              const char* protocol, bool apply_escalation) {
    DecisionExecutionResult result;
    std::vector<DecisionLabels> labels;
    // Each question's reads (decision_read_nodes): its label characters as the model's tokens,
    // each one token.
    std::vector<std::vector<DecisionReadNode>> nodes;
    std::vector<GenerationRequest> questions;
    std::map<std::string, ninfer::TokenId> resolved;
    const auto token = [&](const std::string& piece) {
        auto found = resolved.find(piece);
        if (found == resolved.end()) {
            const std::vector<ninfer::TokenId> ids = lease.service().tokenize(piece, false);
            if (ids.size() != 1) {
                bad_request("label " + piece + " is not one token of the model's tokenizer",
                            "questions");
            }
            found = resolved.emplace(piece, ids.front()).first;
        }
        return found->second;
    };
    const auto wide_labels_ok = [&](const DecisionLabels& candidate) {
        for (const std::string& code : candidate.texts) {
            std::vector<ninfer::TokenId> pieces;
            pieces.reserve(code.size());
            for (const char ch : code) { pieces.push_back(token(std::string(1, ch))); }
            if (lease.service().tokenize(code, false) != pieces) { return false; }
        }
        return true;
    };
    const bool has_media = request_has_media(request, conversation);
    if (has_media) {
        if (!lease.service().options().enable_vision) {
            ApiError error;
            error.status  = 501;
            error.type    = "not_implemented_error";
            error.param   = request.media.empty() ? "conversation.messages" : "images";
            error.message = "the served model reads no images or video";
            throw ApiException(std::move(error));
        }
        std::vector<ContentPart*> media;
        for (ContentPart& part : request.media) { media.push_back(&part); }
        if (conversation != nullptr) {
            for (ChatTurn& turn : conversation->messages) {
                for (ContentPart& part : turn.content) {
                    if (part.kind != ContentKind::Text) { media.push_back(&part); }
                }
            }
        }
        if (!media.empty()) {
            // Bound owned copies before materializing sources. Later character reads refer to these
            // requests, not new media copies; Runoff and L0 also own rotated listings.
            std::size_t copies = 1 + request.questions.size();
            if (request.debias == DecisionDebias::Runoff || request.runoff) {
                ++copies;
                for (const DecisionQuestion& question : request.questions) {
                    if (question.type == DecisionType::Choice) {
                        copies += 2 * question.options.size();
                    }
                }
            } else if (request.debias == DecisionDebias::L0) {
                for (const DecisionQuestion& question : request.questions) {
                    if (question.type == DecisionType::Choice) {
                        const std::size_t n_shifts =
                            request.l0.max_permutations
                                ? std::min(question.options.size(), *request.l0.max_permutations)
                                : question.options.size();
                        copies += n_shifts;
                    }
                }
            }
            lease.service().acquire_read_media(media, kMaximumDecisionMediaCopies / copies,
                                               [&req] { return client_disconnected(req); });
        }
    }
    // Resolve the wide-label alphabet for the request once: try fixed-width digits first,
    // falling back to two-character letter+digit codes (A0..Z9) when the tokenizer groups
    // consecutive digits (e.g. Flint, DeepSeek-V4.1, Inkling 2, Muse Glimmer).
    WideLabelStyle wide_style = WideLabelStyle::Digits;
    for (const DecisionQuestion& question : request.questions) {
        const DecisionLabels digits =
            decision_labels(question, WideLabelStyle::Digits, request.first_level);
        if (digits.width <= 1) { continue; }
        if (wide_labels_ok(digits)) { continue; }
        wide_style = WideLabelStyle::LetterDigit;
        break;
    }
    result.wide_style = wide_style;
    for (const DecisionQuestion& question : request.questions) {
        labels.push_back(decision_labels(question, wide_style, request.first_level));
        nodes.push_back(decision_read_nodes(labels.back(), token));
        if (labels.back().width > 1 && !wide_labels_ok(labels.back())) {
            const std::string& sample = labels.back().texts.back();
            bad_request("the model's tokenizer does not read " + sample + " one character at a time",
                        "questions");
        }
        questions.push_back(make_decision_read(request, question, nodes.back().front().readout,
                                               conversation, wide_style));
    }

    GenerationService& service = lease.service();
    const auto cancelled       = [&req] { return client_disconnected(req); };
    // A read is never continued, so its own continuation is the first the cache evicts, and it
    // starts no session lineage.
    const ninfer::ContextCacheHints read_cache{
        .retention            = ninfer::CacheRetentionHint::Disposable,
        .update_session_index = false,
    };
    const RequestLogMetadata metadata{.model = request.model};

    // Runs `reads` (chunked at kMaximumGenerationBranches = 1024) and returns their first tokens'
    // records in order.
    const auto run_reads_chunk = [&](std::span<const BranchRead> chunk, bool allow_branches) {
        std::vector<ninfer::TokenLogprob> records;
        records.reserve(chunk.size());
        std::optional<PreparedRequest> branched;
        if (allow_branches && service.runs_branches()) {
            try {
                branched.emplace(
                    service.submit_branches(chunk, {.phase_timings = true}, cancelled, read_cache));
            } catch (const std::length_error&) {
                // A read longer past the state than one shared pass holds: the windows read them.
            }
        }
        if (branched) {
            PreparedRequest& prepared = *branched;
            const std::shared_ptr<RequestLifecycle> lifecycle =
                begin_request(make_request_log_context(++request_seq_, protocol,
                                                       *chunk.front().request, metadata, prepared));
            GenerationOutcome outcome;
            try {
                outcome = service.run(prepared, nullptr, cancelled);
            } catch (const ApiException& exception) {
                lifecycle->failure(make_generation_request_failure(exception.error()));
                throw;
            }
            lifecycle->done(outcome);
            if (outcome.branches.size() != chunk.size()) {
                throw std::logic_error(
                    "the branched read returned a record count unlike its reads");
            }
            for (ninfer::BranchResult& branch : outcome.branches) {
                result.input_tokens += static_cast<int>(branch.prompt_tokens);
                result.output_tokens += 1;
                records.push_back(std::move(branch.first));
            }
            return records;
        }
        const std::size_t lanes =
            std::max<std::size_t>(1, static_cast<std::size_t>(service.options().max_concurrency));
        for (std::size_t begin = 0; begin < chunk.size();) {
            const std::size_t end =
                std::min(begin == 0 ? std::size_t{1} : begin + lanes, chunk.size());
            std::vector<StagedRequest> staged;
            for (std::size_t index = begin; index < end; ++index) {
                staged.push_back(service.stage_read(chunk[index], {.phase_timings = true},
                                                    cancelled, read_cache));
            }
            std::vector<PreparedRequest> batch = service.submit_group(std::move(staged));
            std::vector<std::shared_ptr<RequestLifecycle>> lifecycles;
            for (std::size_t offset = 0; offset < batch.size(); ++offset) {
                lifecycles.push_back(begin_request(make_request_log_context(
                    ++request_seq_, protocol, *chunk[begin + offset].request, metadata,
                    batch[offset])));
            }
            for (std::size_t offset = 0; offset < batch.size(); ++offset) {
                GenerationOutcome outcome;
                try {
                    outcome = service.run(batch[offset], nullptr, cancelled);
                } catch (const ApiException& exception) {
                    lifecycles[offset]->failure(make_generation_request_failure(exception.error()));
                    throw;
                }
                lifecycles[offset]->done(outcome);
                result.input_tokens += outcome.prompt_tokens;
                result.output_tokens += outcome.completion_tokens;
                if (outcome.content_logprobs.empty()) {
                    throw std::runtime_error("the decision read produced no answer token");
                }
                records.push_back(std::move(outcome.content_logprobs.front()));
            }
            begin = end;
        }
        return records;
    };

    const auto run_reads = [&](std::span<const BranchRead> reads, bool allow_branches) {
        std::vector<ninfer::TokenLogprob> all;
        all.reserve(reads.size());
        for (std::size_t off = 0; off < reads.size(); off += ninfer::kMaximumGenerationBranches) {
            const std::size_t count =
                std::min<std::size_t>(ninfer::kMaximumGenerationBranches, reads.size() - off);
            std::vector<ninfer::TokenLogprob> part =
                run_reads_chunk(reads.subspan(off, count), allow_branches);
            all.insert(all.end(), std::make_move_iterator(part.begin()),
                       std::make_move_iterator(part.end()));
        }
        return all;
    };

    const auto run_generations = [&](std::span<const GenerationRequest> requests) {
        std::vector<GenerationOutcome> outcomes;
        outcomes.reserve(requests.size());
        const std::size_t lanes =
            std::max<std::size_t>(1, static_cast<std::size_t>(service.options().max_concurrency));
        for (std::size_t begin = 0; begin < requests.size();) {
            const std::size_t end = std::min(begin + lanes, requests.size());
            std::vector<StagedRequest> staged;
            for (std::size_t index = begin; index < end; ++index) {
                staged.push_back(service.stage(requests[index], GenerationConsumerMode::Aggregate,
                                               {.phase_timings = true}, cancelled, read_cache));
            }
            std::vector<PreparedRequest> batch = service.submit_group(std::move(staged));
            std::vector<std::shared_ptr<RequestLifecycle>> lifecycles;
            for (std::size_t offset = 0; offset < batch.size(); ++offset) {
                lifecycles.push_back(begin_request(make_request_log_context(
                    ++request_seq_, protocol, requests[begin + offset], metadata, batch[offset])));
            }
            for (std::size_t offset = 0; offset < batch.size(); ++offset) {
                GenerationOutcome outcome;
                try {
                    outcome = service.run(batch[offset], nullptr, cancelled);
                } catch (const ApiException& exception) {
                    lifecycles[offset]->failure(make_generation_request_failure(exception.error()));
                    throw;
                }
                lifecycles[offset]->done(outcome);
                result.input_tokens += outcome.prompt_tokens;
                result.output_tokens += outcome.completion_tokens;
                outcomes.push_back(std::move(outcome));
            }
            begin = end;
        }
        return outcomes;
    };

    const auto reads_of = [&](std::span<const std::size_t> which, std::vector<std::size_t>& first) {
        std::vector<BranchRead> reads;
        for (const std::size_t q : which) {
            first.push_back(reads.size());
            for (const DecisionReadNode& node : nodes[q]) {
                reads.push_back(BranchRead{.request      = &questions[q],
                                           .continuation = node.continuation,
                                           .readout      = node.readout});
            }
        }
        return reads;
    };
    const auto answer_of = [&](std::size_t q, std::span<const ninfer::TokenLogprob> records,
                               std::size_t first) {
        std::vector<const ninfer::TokenLogprob*> pointers;
        for (std::size_t n = 0; n < nodes[q].size(); ++n) {
            pointers.push_back(&records[first + n]);
        }
        return read_decision(pointers, nodes[q], labels[q]);
    };

    result.answers.resize(request.questions.size());
    std::vector<bool> answered_by_low(request.questions.size(), false);
    if (request.thinking_mode == DecisionThinkingMode::Low) {
        std::vector<GenerationRequest> reasoning;
        reasoning.reserve(request.questions.size());
        for (const DecisionQuestion& question : request.questions) {
            reasoning.push_back(
                make_decision_reasoning(request, question, conversation, wide_style));
        }
        const std::vector<GenerationOutcome> thought = run_generations(reasoning);
        std::vector<GenerationRequest> reasoned;
        reasoned.reserve(request.questions.size());
        std::vector<BranchRead> after;
        std::vector<std::size_t> after_first;
        std::vector<std::size_t> after_of;
        std::vector<std::size_t> before_answer;
        for (std::size_t q = 0; q < request.questions.size(); ++q) {
            const std::optional<std::size_t> end =
                decision_reasoning_end(thought[q].tokens, thought[q].content_logprobs);
            if (!end) { continue; }
            reasoned.push_back(
                make_decision_reasoned_read(reasoning[q], nodes[q].front().readout));
            after_first.push_back(after.size());
            after_of.push_back(q);
            before_answer.push_back(*end);
            const auto reasoning_tokens = std::span(thought[q].tokens).first(*end);
            for (const DecisionReadNode& node : nodes[q]) {
                std::vector<ninfer::TokenId> continuation(reasoning_tokens.begin(),
                                                          reasoning_tokens.end());
                continuation.insert(continuation.end(), node.continuation.begin(),
                                    node.continuation.end());
                after.push_back(BranchRead{.request      = &reasoned.back(),
                                           .continuation = std::move(continuation),
                                           .readout      = node.readout});
            }
        }
        if (!after.empty()) {
            const std::vector<ninfer::TokenLogprob> read_after = run_reads(after, !has_media);
            for (std::size_t r = 0; r < after_of.size(); ++r) {
                const std::size_t q     = after_of[r];
                DecisionAnswer answer   = answer_of(q, read_after, after_first[r]);
                answer.reasoned         = true;
                answer.reasoning_tokens = static_cast<std::uint32_t>(before_answer[r]);
                result.answers[q]       = std::move(answer);
                answered_by_low[q]      = true;
            }
        }
    }

    // Partition remaining questions into direct reads, Runoff choices, and AnyJev L0 choices.
    const bool use_runoff = request.debias == DecisionDebias::Runoff || request.runoff;
    const bool use_l0     = request.debias == DecisionDebias::L0;
    std::vector<std::size_t> direct;
    std::vector<std::size_t> runoff;
    std::vector<std::size_t> l0_choices;
    for (std::size_t q = 0; q < request.questions.size(); ++q) {
        if (answered_by_low[q]) { continue; }
        if (use_runoff && request.questions[q].type == DecisionType::Choice) {
            runoff.push_back(q);
        } else if (use_l0 && request.questions[q].type == DecisionType::Choice) {
            l0_choices.push_back(q);
        } else {
            direct.push_back(q);
        }
    }

    // 1. Direct reads and Runoff pointwise judgements in one shared pass.
    std::vector<std::size_t> first;
    std::vector<BranchRead> reads = reads_of(direct, first);
    DecisionQuestion noul_model;
    noul_model.type                  = DecisionType::Noul;
    const DecisionLabels noul_labels = decision_labels(noul_model);
    std::vector<DecisionReadNode> noul_nodes;
    std::vector<GenerationRequest> judgements;
    std::vector<std::size_t> judged_first;
    if (!runoff.empty()) {
        noul_nodes            = decision_read_nodes(noul_labels, token);
        std::size_t pointwise = 0;
        for (const std::size_t q : runoff) { pointwise += request.questions[q].options.size(); }
        judgements.reserve(pointwise);
        for (const std::size_t q : runoff) {
            judged_first.push_back(reads.size());
            const DecisionQuestion& question = request.questions[q];
            for (const std::size_t option : runoff_order(question)) {
                judgements.push_back(make_runoff_pointwise(request, question,
                                                           question.options[option],
                                                           noul_nodes.front().readout, conversation));
                reads.push_back(BranchRead{.request = &judgements.back(),
                                           .readout = noul_nodes.front().readout});
            }
        }
    }
    const std::vector<ninfer::TokenLogprob> records =
        reads.empty() ? std::vector<ninfer::TokenLogprob>{} : run_reads(reads, !has_media);
    for (std::size_t k = 0; k < direct.size(); ++k) {
        result.answers[direct[k]] = answer_of(direct[k], records, first[k]);
    }

    // 2. Runoff second pass.
    if (!runoff.empty()) {
        DecisionRequest listed_request = request;
        listed_request.layout          = DecisionLayout::StateFirst;
        std::vector<RunoffCandidates> candidates;
        std::vector<DecisionQuestion> listings;
        std::vector<DecisionLabels> listing_labels;
        std::vector<std::vector<DecisionReadNode>> listing_nodes;
        std::size_t listing_count = 0;
        for (std::size_t k = 0; k < runoff.size(); ++k) {
            const DecisionQuestion& question = request.questions[runoff[k]];
            std::vector<DecisionAnswer> judged;
            for (std::size_t n = 0; n < question.options.size(); ++n) {
                judged.push_back(read_decision(records[judged_first[k] + n], noul_labels,
                                               noul_nodes.front().readout));
            }
            candidates.push_back(runoff_consider(question, judged));
            listing_count += candidates.back().ranking.size();
        }
        listings.reserve(listing_count);
        std::vector<GenerationRequest> listing_reads;
        listing_reads.reserve(listing_count);
        std::vector<BranchRead> second;
        std::vector<std::size_t> listing_first;
        for (std::size_t k = 0; k < runoff.size(); ++k) {
            const DecisionQuestion& question = request.questions[runoff[k]];
            for (std::size_t shift = 0; shift < candidates[k].ranking.size(); ++shift) {
                listings.push_back(runoff_listing(question, candidates[k], shift));
                listing_labels.push_back(
                    decision_labels(listings.back(), wide_style, request.first_level));
                listing_nodes.push_back(decision_read_nodes(listing_labels.back(), token));
                listing_reads.push_back(make_decision_read(listed_request, listings.back(),
                                                           listing_nodes.back().front().readout,
                                                           conversation, wide_style));
                listing_first.push_back(second.size());
                for (const DecisionReadNode& node : listing_nodes.back()) {
                    second.push_back(BranchRead{.request      = &listing_reads.back(),
                                                .continuation = node.continuation,
                                                .readout      = node.readout});
                }
            }
        }
        const std::vector<ninfer::TokenLogprob> listed = run_reads(second, !has_media);
        std::size_t listing                            = 0;
        for (std::size_t k = 0; k < runoff.size(); ++k) {
            std::vector<DecisionAnswer> listing_answers;
            for (std::size_t shift = 0; shift < candidates[k].ranking.size(); ++shift) {
                std::vector<const ninfer::TokenLogprob*> pointers;
                for (std::size_t n = 0; n < listing_nodes[listing].size(); ++n) {
                    pointers.push_back(&listed[listing_first[listing] + n]);
                }
                listing_answers.push_back(
                    read_decision(pointers, listing_nodes[listing], listing_labels[listing]));
                ++listing;
            }
            result.answers[runoff[k]] =
                runoff_choose(request.questions[runoff[k]], candidates[k], listing_answers);
        }
    }

    // 3. AnyJev L0 debiasing: optional content-free probes (isolated pass, auto-cached in
    // BranchMemo), then cyclic shifts (either full batch or adaptive van der Corput waves).
    if (use_l0) {
        const bool want_cf = request.l0.prior == DecisionPrior::ContentFree;
        DecisionRequest listed_request = request;
        listed_request.layout          = DecisionLayout::StateFirst;

        // Content-free prior for direct non-box questions (noul / score) when requested.
        if (want_cf && !direct.empty()) {
            const auto probes = l0_content_free_probes();
            std::vector<std::size_t> cf_targets;
            for (const std::size_t q : direct) {
                if (request.questions[q].type != DecisionType::Box) { cf_targets.push_back(q); }
            }
            if (!cf_targets.empty()) {
                std::vector<GenerationRequest> probe_reqs;
                probe_reqs.reserve(cf_targets.size() * probes.size());
                std::vector<BranchRead> probe_reads;
                std::vector<std::size_t> probe_first;
                for (const std::size_t q : cf_targets) {
                    for (const std::string_view probe : probes) {
                        DecisionRequest probe_req = listed_request;
                        probe_req.state           = std::string(probe);
                        probe_req.media.clear();
                        probe_reqs.push_back(make_decision_read(
                            probe_req, request.questions[q], nodes[q].front().readout, nullptr,
                            wide_style));
                        probe_first.push_back(probe_reads.size());
                        for (const DecisionReadNode& node : nodes[q]) {
                            probe_reads.push_back(BranchRead{.request      = &probe_reqs.back(),
                                                             .continuation = node.continuation,
                                                             .readout      = node.readout});
                        }
                    }
                }
                const std::vector<ninfer::TokenLogprob> probe_records =
                    run_reads(probe_reads, true);
                const double strength = l0_effective_prior_strength(request.l0);
                std::size_t idx       = 0;
                for (const std::size_t q : cf_targets) {
                    std::vector<std::vector<double>> dists;
                    dists.reserve(probes.size());
                    for (std::size_t p = 0; p < probes.size(); ++p) {
                        const DecisionAnswer pa = answer_of(q, probe_records, probe_first[idx++]);
                        dists.push_back(pa.probabilities);
                    }
                    const std::vector<double> prior = l0_mean_prior(dists);
                    result.answers[q].probabilities =
                        l0_apply_prior(result.answers[q].probabilities, prior, strength);
                    double top1 = 0.0, top2 = 0.0;
                    for (const double prob : result.answers[q].probabilities) {
                        if (prob >= top1) {
                            top2 = top1;
                            top1 = prob;
                        } else if (prob > top2) {
                            top2 = prob;
                        }
                    }
                    result.answers[q].margin = result.answers[q].probabilities.size() >= 2
                                                   ? (top1 - top2)
                                                   : 1.0;
                    result.answers[q].l0 = L0Diagnostics{.shifts_used        = 1,
                                                         .permutations_total = 1,
                                                         .order_flip_raw     = 0.0,
                                                         .order_flip_l0      = 0.0,
                                                         .prior_method       = "content_free",
                                                         .prior_strength     = strength};
                }
            }
        }

        if (!l0_choices.empty()) {
            struct ChoiceL0State {
                std::size_t q_index = 0;
                std::vector<std::vector<std::size_t>> perms;
                std::vector<DecisionQuestion> shifted_questions;
                std::vector<DecisionLabels> shift_labels;
                std::vector<std::vector<DecisionReadNode>> shift_nodes;
                std::vector<GenerationRequest> shift_reqs;
                std::vector<std::vector<double>> cf_priors; // aligned with perms when want_cf
            };
            std::vector<ChoiceL0State> states(l0_choices.size());
            for (std::size_t c = 0; c < l0_choices.size(); ++c) {
                const std::size_t q              = l0_choices[c];
                const DecisionQuestion& question = request.questions[q];
                ChoiceL0State& st                = states[c];
                st.q_index                       = q;
                st.perms                         = l0_perms_for(question, request.l0);
                st.shifted_questions.reserve(st.perms.size());
                st.shift_labels.reserve(st.perms.size());
                st.shift_nodes.reserve(st.perms.size());
                st.shift_reqs.reserve(st.perms.size());
                for (const auto& perm : st.perms) {
                    st.shifted_questions.push_back(l0_permuted_question(question, perm));
                    st.shift_labels.push_back(decision_labels(st.shifted_questions.back(),
                                                              wide_style, request.first_level));
                    st.shift_nodes.push_back(decision_read_nodes(st.shift_labels.back(), token));
                    st.shift_reqs.push_back(make_decision_read(
                        listed_request, st.shifted_questions.back(),
                        st.shift_nodes.back().front().readout, conversation, wide_style));
                }
            }

            // Score content-free probes in a separate call so probe batching never perturbs real
            // prompts' logits; BranchMemo automatically caches probe records across requests.
            if (want_cf) {
                const auto probes = l0_content_free_probes();
                std::size_t total_probe_reqs = 0;
                for (const ChoiceL0State& st : states) {
                    total_probe_reqs += st.perms.size() * probes.size();
                }
                std::vector<GenerationRequest> probe_reqs;
                probe_reqs.reserve(total_probe_reqs);
                std::vector<BranchRead> probe_reads;
                std::vector<std::size_t> probe_first;
                for (const ChoiceL0State& st : states) {
                    for (std::size_t s = 0; s < st.perms.size(); ++s) {
                        for (const std::string_view probe : probes) {
                            DecisionRequest probe_req = listed_request;
                            probe_req.state           = std::string(probe);
                            probe_req.media.clear();
                            probe_reqs.push_back(make_decision_read(
                                probe_req, st.shifted_questions[s],
                                st.shift_nodes[s].front().readout, nullptr, wide_style));
                            probe_first.push_back(probe_reads.size());
                            for (const DecisionReadNode& node : st.shift_nodes[s]) {
                                probe_reads.push_back(BranchRead{.request      = &probe_reqs.back(),
                                                                 .continuation = node.continuation,
                                                                 .readout      = node.readout});
                            }
                        }
                    }
                }
                const std::vector<ninfer::TokenLogprob> probe_records =
                    run_reads(probe_reads, true);
                std::size_t idx = 0;
                for (ChoiceL0State& st : states) {
                    st.cf_priors.reserve(st.perms.size());
                    for (std::size_t s = 0; s < st.perms.size(); ++s) {
                        std::vector<std::vector<double>> dists;
                        dists.reserve(probes.size());
                        for (std::size_t p = 0; p < probes.size(); ++p) {
                            const std::size_t first_rec = probe_first[idx++];
                            std::vector<const ninfer::TokenLogprob*> ptrs;
                            for (std::size_t n = 0; n < st.shift_nodes[s].size(); ++n) {
                                ptrs.push_back(&probe_records[first_rec + n]);
                            }
                            dists.push_back(
                                read_decision(ptrs, st.shift_nodes[s], st.shift_labels[s])
                                    .probabilities);
                        }
                        st.cf_priors.push_back(l0_mean_prior(dists));
                    }
                }
            }

            std::vector<std::size_t> batched_idx;
            std::vector<std::size_t> adaptive_idx;
            for (std::size_t c = 0; c < states.size(); ++c) {
                const bool use_adaptive =
                    request.l0.adaptive_shifts &&
                    request.questions[states[c].q_index].options.size() >= 3 &&
                    states[c].perms.size() > request.l0.adaptive_min_shifts;
                (use_adaptive ? adaptive_idx : batched_idx).push_back(c);
            }

            const std::string_view applied_prior = want_cf ? "content_free" : "none";

            // Non-adaptive L0 choices: all shifts in one shared pass (chunked <= 1024).
            if (!batched_idx.empty()) {
                std::vector<BranchRead> shift_reads;
                std::vector<std::size_t> shift_first;
                for (const std::size_t c : batched_idx) {
                    const ChoiceL0State& st = states[c];
                    for (std::size_t s = 0; s < st.perms.size(); ++s) {
                        shift_first.push_back(shift_reads.size());
                        for (const DecisionReadNode& node : st.shift_nodes[s]) {
                            shift_reads.push_back(BranchRead{.request      = &st.shift_reqs[s],
                                                             .continuation = node.continuation,
                                                             .readout      = node.readout});
                        }
                    }
                }
                const std::vector<ninfer::TokenLogprob> shift_records =
                    run_reads(shift_reads, !has_media);
                std::size_t idx = 0;
                for (const std::size_t c : batched_idx) {
                    const ChoiceL0State& st = states[c];
                    std::vector<DecisionAnswer> shift_answers;
                    shift_answers.reserve(st.perms.size());
                    for (std::size_t s = 0; s < st.perms.size(); ++s) {
                        const std::size_t first_rec = shift_first[idx++];
                        std::vector<const ninfer::TokenLogprob*> ptrs;
                        for (std::size_t n = 0; n < st.shift_nodes[s].size(); ++n) {
                            ptrs.push_back(&shift_records[first_rec + n]);
                        }
                        shift_answers.push_back(
                            read_decision(ptrs, st.shift_nodes[s], st.shift_labels[s]));
                    }
                    result.answers[st.q_index] = l0_combine_answers(
                        shift_answers, st.perms, request.l0, st.perms.size(), st.cf_priors,
                        applied_prior);
                }
            }

            // Adaptive L0 choices: van der Corput spread order in waves of `adaptive_wave`.
            if (!adaptive_idx.empty()) {
                struct AdaptiveProgress {
                    std::size_t state_idx = 0;
                    std::vector<std::size_t> order;
                    std::vector<DecisionAnswer> answers;
                    std::vector<std::vector<std::size_t>> used_perms;
                    std::vector<std::vector<double>> used_priors;
                    bool active = true;
                };
                std::vector<AdaptiveProgress> prog;
                prog.reserve(adaptive_idx.size());
                std::size_t max_perms = 0;
                for (const std::size_t c : adaptive_idx) {
                    const std::size_t p_count = states[c].perms.size();
                    max_perms                 = std::max(max_perms, p_count);
                    prog.push_back(AdaptiveProgress{.state_idx = c,
                                                    .order     = l0_spread_order(p_count)});
                }
                const std::size_t wave = std::max<std::size_t>(1, request.l0.adaptive_wave);
                for (std::size_t start = 0; start < max_perms; start += wave) {
                    if (start > 0 && start >= request.l0.adaptive_min_shifts) {
                        for (AdaptiveProgress& item : prog) {
                            if (!item.active ||
                                item.answers.size() < request.l0.adaptive_min_shifts) {
                                continue;
                            }
                            const DecisionAnswer running = l0_combine_answers(
                                item.answers, item.used_perms, request.l0,
                                states[item.state_idx].perms.size(), item.used_priors,
                                applied_prior);
                            if (l0_log_margin(running.probabilities) >=
                                request.l0.adaptive_margin) {
                                item.active = false;
                            }
                        }
                    }
                    struct PendingRead {
                        std::size_t prog_idx  = 0;
                        std::size_t shift_idx = 0;
                        std::size_t first_rec = 0;
                    };
                    std::vector<BranchRead> wave_reads;
                    std::vector<PendingRead> pending;
                    for (std::size_t pi = 0; pi < prog.size(); ++pi) {
                        AdaptiveProgress& item = prog[pi];
                        if (!item.active) { continue; }
                        const ChoiceL0State& st = states[item.state_idx];
                        const std::size_t end   = std::min(start + wave, item.order.size());
                        for (std::size_t pos = start; pos < end; ++pos) {
                            const std::size_t s = item.order[pos];
                            pending.push_back(PendingRead{
                                .prog_idx = pi, .shift_idx = s, .first_rec = wave_reads.size()});
                            for (const DecisionReadNode& node : st.shift_nodes[s]) {
                                wave_reads.push_back(BranchRead{.request      = &st.shift_reqs[s],
                                                                .continuation = node.continuation,
                                                                .readout      = node.readout});
                            }
                        }
                    }
                    if (wave_reads.empty()) { break; }
                    const std::vector<ninfer::TokenLogprob> wave_records =
                        run_reads(wave_reads, !has_media);
                    for (const PendingRead& entry : pending) {
                        AdaptiveProgress& item  = prog[entry.prog_idx];
                        const ChoiceL0State& st = states[item.state_idx];
                        const std::size_t s     = entry.shift_idx;
                        std::vector<const ninfer::TokenLogprob*> ptrs;
                        for (std::size_t n = 0; n < st.shift_nodes[s].size(); ++n) {
                            ptrs.push_back(&wave_records[entry.first_rec + n]);
                        }
                        item.answers.push_back(
                            read_decision(ptrs, st.shift_nodes[s], st.shift_labels[s]));
                        item.used_perms.push_back(st.perms[s]);
                        if (want_cf) { item.used_priors.push_back(st.cf_priors[s]); }
                    }
                }
                for (const AdaptiveProgress& item : prog) {
                    const ChoiceL0State& st    = states[item.state_idx];
                    result.answers[st.q_index] = l0_combine_answers(
                        item.answers, item.used_perms, request.l0, st.perms.size(),
                        item.used_priors, applied_prior);
                }
            }
        }
    }

    // 4. Recheck near ties alone outside any shared pass.
    for (const std::size_t q : direct) {
        if (result.answers[q].margin >= request.recheck_margin) { continue; }
        const std::array<std::size_t, 1> one{q};
        std::vector<std::size_t> alone_first;
        std::vector<BranchRead> alone = reads_of(one, alone_first);
        for (BranchRead& read : alone) { read.memo = false; }
        const std::vector<ninfer::TokenLogprob> again = run_reads(alone, !has_media);
        result.answers[q]                             = answer_of(q, again, 0);
    }

    // 5. Adaptive CoT escalation (bounded by server-wide sliding-window DecisionCoTBudget).
    if (apply_escalation && request.thinking_mode == DecisionThinkingMode::Skip) {
        std::vector<std::pair<double, std::size_t>> want;
        for (std::size_t q = 0; q < request.questions.size(); ++q) {
            if (answered_by_low[q]) { continue; }
            if (request.adaptive_log_margin) {
                const double lm = l0_log_margin(result.answers[q].probabilities);
                if (lm < request.reasoning_tau) { want.emplace_back(lm, q); }
            } else if (result.answers[q].margin < request.reasoning_margin) {
                want.emplace_back(result.answers[q].margin, q);
            }
        }
        std::stable_sort(want.begin(), want.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<std::size_t> want_sorted;
        want_sorted.reserve(want.size());
        for (const auto& entry : want) { want_sorted.push_back(entry.second); }
        const std::vector<std::size_t> chosen =
            decision_budget_.reserve(request.questions.size(), want_sorted);
        if (!chosen.empty()) {
            escalate_decisions(request, conversation, wide_style, chosen, result.answers, lease,
                               req, protocol, result.input_tokens, result.output_tokens);
        }
    }
    return result;
}

void HttpServer::escalate_decisions(const DecisionRequest& request,
                                    const GenerationRequest* conversation,
                                    WideLabelStyle wide_style, std::span<const std::size_t> chosen,
                                    std::vector<DecisionAnswer>& answers,
                                    ModelRegistry::Lease& lease, const httplib::Request& req,
                                    const char* protocol, int& input_tokens, int& output_tokens) {
    if (chosen.empty()) { return; }
    GenerationService& service = lease.service();
    const bool has_media       = request_has_media(request, conversation);
    const auto cancelled       = [&req] { return client_disconnected(req); };
    const ninfer::ContextCacheHints read_cache{
        .retention            = ninfer::CacheRetentionHint::Disposable,
        .update_session_index = false,
    };
    const RequestLogMetadata metadata{.model = request.model};
    std::map<std::string, ninfer::TokenId> resolved;
    const auto token = [&](const std::string& piece) {
        auto found = resolved.find(piece);
        if (found == resolved.end()) {
            const std::vector<ninfer::TokenId> ids = service.tokenize(piece, false);
            if (ids.size() != 1) {
                bad_request("label " + piece + " is not one token of the model's tokenizer",
                            "questions");
            }
            found = resolved.emplace(piece, ids.front()).first;
        }
        return found->second;
    };

    std::vector<DecisionLabels> labels;
    std::vector<std::vector<DecisionReadNode>> nodes;
    std::vector<GenerationRequest> reasoning;
    labels.reserve(chosen.size());
    nodes.reserve(chosen.size());
    reasoning.reserve(chosen.size());
    for (const std::size_t q : chosen) {
        labels.push_back(decision_labels(request.questions[q], wide_style, request.first_level));
        nodes.push_back(decision_read_nodes(labels.back(), token));
        reasoning.push_back(
            make_decision_reasoning(request, request.questions[q], conversation, wide_style));
    }

    // Run reasoning generations a lane's worth at a time.
    std::vector<GenerationOutcome> thought;
    thought.reserve(reasoning.size());
    const std::size_t lanes =
        std::max<std::size_t>(1, static_cast<std::size_t>(service.options().max_concurrency));
    for (std::size_t begin = 0; begin < reasoning.size();) {
        const std::size_t end = std::min(begin + lanes, reasoning.size());
        std::vector<StagedRequest> staged;
        for (std::size_t index = begin; index < end; ++index) {
            staged.push_back(service.stage(reasoning[index], GenerationConsumerMode::Aggregate,
                                           {.phase_timings = true}, cancelled, read_cache));
        }
        std::vector<PreparedRequest> batch = service.submit_group(std::move(staged));
        std::vector<std::shared_ptr<RequestLifecycle>> lifecycles;
        for (std::size_t offset = 0; offset < batch.size(); ++offset) {
            lifecycles.push_back(begin_request(make_request_log_context(
                ++request_seq_, protocol, reasoning[begin + offset], metadata, batch[offset])));
        }
        for (std::size_t offset = 0; offset < batch.size(); ++offset) {
            GenerationOutcome outcome;
            try {
                outcome = service.run(batch[offset], nullptr, cancelled);
            } catch (const ApiException& exception) {
                lifecycles[offset]->failure(make_generation_request_failure(exception.error()));
                throw;
            }
            lifecycles[offset]->done(outcome);
            input_tokens += outcome.prompt_tokens;
            output_tokens += outcome.completion_tokens;
            thought.push_back(std::move(outcome));
        }
        begin = end;
    }

    std::vector<GenerationRequest> reasoned;
    reasoned.reserve(chosen.size());
    std::vector<BranchRead> after;
    std::vector<std::size_t> after_first;
    std::vector<std::size_t> after_of;
    std::vector<std::size_t> before_answer;
    for (std::size_t k = 0; k < chosen.size(); ++k) {
        const std::optional<std::size_t> end =
            decision_reasoning_end(thought[k].tokens, thought[k].content_logprobs);
        if (!end) { continue; }
        reasoned.push_back(make_decision_reasoned_read(reasoning[k], nodes[k].front().readout));
        after_first.push_back(after.size());
        after_of.push_back(k);
        before_answer.push_back(*end);
        const auto reasoning_tokens = std::span(thought[k].tokens).first(*end);
        for (const DecisionReadNode& node : nodes[k]) {
            std::vector<ninfer::TokenId> continuation(reasoning_tokens.begin(),
                                                      reasoning_tokens.end());
            continuation.insert(continuation.end(), node.continuation.begin(),
                                node.continuation.end());
            after.push_back(BranchRead{.request      = &reasoned.back(),
                                       .continuation = std::move(continuation),
                                       .readout      = node.readout});
        }
    }
    if (after.empty()) { return; }

    // Read labels after reasoning (chunked <= 1024).
    std::vector<ninfer::TokenLogprob> read_after;
    read_after.reserve(after.size());
    for (std::size_t off = 0; off < after.size(); off += ninfer::kMaximumGenerationBranches) {
        const std::size_t count =
            std::min<std::size_t>(ninfer::kMaximumGenerationBranches, after.size() - off);
        const auto chunk = std::span<const BranchRead>(after).subspan(off, count);
        std::optional<PreparedRequest> branched;
        if (service.runs_branches() && !has_media) {
            try {
                branched.emplace(
                    service.submit_branches(chunk, {.phase_timings = true}, cancelled, read_cache));
            } catch (const std::length_error&) {}
        }
        if (branched) {
            PreparedRequest& prepared = *branched;
            const std::shared_ptr<RequestLifecycle> lifecycle =
                begin_request(make_request_log_context(++request_seq_, protocol,
                                                       *chunk.front().request, metadata, prepared));
            GenerationOutcome outcome;
            try {
                outcome = service.run(prepared, nullptr, cancelled);
            } catch (const ApiException& exception) {
                lifecycle->failure(make_generation_request_failure(exception.error()));
                throw;
            }
            lifecycle->done(outcome);
            if (outcome.branches.size() != chunk.size()) {
                throw std::logic_error(
                    "the branched read returned a record count unlike its reads");
            }
            for (ninfer::BranchResult& branch : outcome.branches) {
                input_tokens += static_cast<int>(branch.prompt_tokens);
                output_tokens += 1;
                read_after.push_back(std::move(branch.first));
            }
        } else {
            for (std::size_t begin = 0; begin < chunk.size();) {
                const std::size_t end =
                    std::min(begin == 0 ? std::size_t{1} : begin + lanes, chunk.size());
                std::vector<StagedRequest> staged;
                for (std::size_t index = begin; index < end; ++index) {
                    staged.push_back(service.stage_read(chunk[index], {.phase_timings = true},
                                                        cancelled, read_cache));
                }
                std::vector<PreparedRequest> batch = service.submit_group(std::move(staged));
                std::vector<std::shared_ptr<RequestLifecycle>> lifecycles;
                for (std::size_t offset = 0; offset < batch.size(); ++offset) {
                    lifecycles.push_back(begin_request(make_request_log_context(
                        ++request_seq_, protocol, *chunk[begin + offset].request, metadata,
                        batch[offset])));
                }
                for (std::size_t offset = 0; offset < batch.size(); ++offset) {
                    GenerationOutcome outcome;
                    try {
                        outcome = service.run(batch[offset], nullptr, cancelled);
                    } catch (const ApiException& exception) {
                        lifecycles[offset]->failure(
                            make_generation_request_failure(exception.error()));
                        throw;
                    }
                    lifecycles[offset]->done(outcome);
                    input_tokens += outcome.prompt_tokens;
                    output_tokens += outcome.completion_tokens;
                    if (outcome.content_logprobs.empty()) {
                        throw std::runtime_error("the decision read produced no answer token");
                    }
                    read_after.push_back(std::move(outcome.content_logprobs.front()));
                }
                begin = end;
            }
        }
    }

    for (std::size_t r = 0; r < after_of.size(); ++r) {
        const std::size_t k = after_of[r];
        const std::size_t q = chosen[k];
        std::vector<const ninfer::TokenLogprob*> pointers;
        for (std::size_t n = 0; n < nodes[k].size(); ++n) {
            pointers.push_back(&read_after[after_first[r] + n]);
        }
        DecisionAnswer answer         = read_decision(pointers, nodes[k], labels[k]);
        answer.reasoned               = true;
        answer.reasoning_tokens       = static_cast<std::uint32_t>(before_answer[r]);
        answer.one_pass_probabilities = std::move(answers[q].probabilities);
        answer.one_pass_margin        = answers[q].margin;
        answer.l0                     = std::move(answers[q].l0);
        answers[q]                    = std::move(answer);
    }
}

void HttpServer::handle_decisions(const httplib::Request& req, httplib::Response& res,
                                  DecisionDialect dialect) {
    const bool system_one = dialect == DecisionDialect::SystemOne;
    const char* protocol  = system_one ? "systemone" : "openai_decisions";
    DecisionRequest request;
    ModelRegistry::Lease lease;
    std::optional<GenerationRequest> conversation;
    try {
        const RequestJson body = parse_json_body(req);
        request       = system_one ? parse_systemone_request(body) : parse_decisions_request(body);
        lease         = lease_model(request.model, req);
        request.model = lease.model();
        if (request.conversation) {
            try {
                conversation =
                    parse_chat_completion_request(*request.conversation, request_limits(options_))
                        .generation;
            } catch (ApiException& exception) {
                ApiError error = exception.error();
                error.param    = "conversation." + error.param;
                throw ApiException(std::move(error));
            }
        }
        validate_decision_media(request, conversation ? &*conversation : nullptr);
        const DecisionExecutionResult executed = execute_decisions(
            request, conversation ? &*conversation : nullptr, lease, req, protocol, true);
        res.set_content(make_decision_response(request, executed.answers, executed.input_tokens,
                                               executed.output_tokens),
                        "application/json");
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
