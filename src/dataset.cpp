#include "tinyllm/dataset.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace tinyllm {
namespace {

bool is_blank_line(const std::string& line) {
    for (const unsigned char character : line) {
        if (character != ' ' && character != '\t' && character != '\r' &&
            character != '\f' && character != '\v') {
            return false;
        }
    }
    return true;
}

}  // namespace

CorpusSplit split_documents(
    const std::vector<std::uint8_t>& corpus,
    std::uint32_t seed) {
    std::vector<std::vector<std::uint8_t>> documents;
    std::unordered_set<std::string> seen;
    std::string current;
    std::size_t duplicate_count = 0;

    const auto flush_document = [&]() {
        if (current.empty()) {
            return;
        }
        std::string key = current;
        if (seen.insert(std::move(key)).second) {
            documents.emplace_back(current.begin(), current.end());
        } else {
            ++duplicate_count;
        }
        current.clear();
    };

    std::size_t line_begin = 0;
    while (line_begin < corpus.size()) {
        std::size_t line_end = line_begin;
        while (line_end < corpus.size() && corpus[line_end] != '\n') {
            ++line_end;
        }
        std::string line(
            corpus.begin() + static_cast<std::ptrdiff_t>(line_begin),
            corpus.begin() + static_cast<std::ptrdiff_t>(line_end));
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (is_blank_line(line)) {
            flush_document();
        } else {
            if (!current.empty()) {
                current.push_back('\n');
            }
            current.append(line);
        }
        line_begin = line_end + (line_end < corpus.size() ? 1 : 0);
    }
    flush_document();

    documents.erase(
        std::remove_if(documents.begin(), documents.end(), [](const auto& document) {
            return document.size() < 2;
        }),
        documents.end());
    if (documents.size() < 2) {
        throw std::invalid_argument(
            "corpus needs at least two unique, non-empty paragraphs separated by blank lines");
    }

    std::vector<std::size_t> order(documents.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 random(seed);
    std::shuffle(order.begin(), order.end(), random);
    const std::size_t validation_count =
        std::min(documents.size() - 1, std::max<std::size_t>(1, documents.size() / 10));

    CorpusSplit split;
    split.duplicate_documents_removed = duplicate_count;
    split.training_documents.reserve(documents.size() - validation_count);
    split.validation_documents.reserve(validation_count);
    for (std::size_t i = 0; i < order.size(); ++i) {
        auto& destination = i < order.size() - validation_count
            ? split.training_documents
            : split.validation_documents;
        destination.push_back(std::move(documents[order[i]]));
    }
    return split;
}

}  // namespace tinyllm
