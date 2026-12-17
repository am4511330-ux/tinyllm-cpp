#include "tinyllm/tokenizer.hpp"

#include <algorithm>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace tinyllm {
namespace {

constexpr char kTokenizerMagic[] = "TLTOK001";
constexpr std::uint32_t kTokenizerVersion = 1;
constexpr std::uint32_t kByteVocabularySize = 256;
constexpr std::size_t kMaximumTokenBytes = 64;

void write_u32(std::ostream& output, std::uint32_t value) {
    const char bytes[] = {
        static_cast<char>(value & 0xFFU),
        static_cast<char>((value >> 8U) & 0xFFU),
        static_cast<char>((value >> 16U) & 0xFFU),
        static_cast<char>((value >> 24U) & 0xFFU),
    };
    output.write(bytes, sizeof(bytes));
}

std::uint32_t read_u32(std::istream& input) {
    unsigned char bytes[4]{};
    input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
    if (!input) {
        throw std::runtime_error("tokenizer file is truncated");
    }
    return static_cast<std::uint32_t>(bytes[0]) |
           (static_cast<std::uint32_t>(bytes[1]) << 8U) |
           (static_cast<std::uint32_t>(bytes[2]) << 16U) |
           (static_cast<std::uint32_t>(bytes[3]) << 24U);
}

std::vector<std::uint32_t> merge_symbols(
    const std::vector<std::uint32_t>& input,
    const std::pair<std::uint32_t, std::uint32_t>& pair,
    std::uint32_t merged_id) {
    std::vector<std::uint32_t> output;
    output.reserve(input.size());
    for (std::size_t index = 0; index < input.size();) {
        if (index + 1 < input.size() &&
            input[index] == pair.first && input[index + 1] == pair.second) {
            output.push_back(merged_id);
            index += 2;
        } else {
            output.push_back(input[index]);
            ++index;
        }
    }
    return output;
}

}  // namespace

const std::vector<std::string>& BpeTokenizer::special_tokens() {
    static const std::vector<std::string> tokens{
        "<|tr|>",
        "<|en|>",
        "<|text|>",
        "<|code|>",
        "<|cpp|>",
        "<|python|>",
        "<|file|>",
        "<|endfile|>",
    };
    return tokens;
}

BpeTokenizer::BpeTokenizer() {
    token_bytes_.reserve(kByteVocabularySize);
    for (std::uint32_t value = 0; value < kByteVocabularySize; ++value) {
        token_bytes_.emplace_back(1, static_cast<char>(value));
    }
}

BpeTokenizer BpeTokenizer::train(
    const std::vector<std::string>& documents,
    std::size_t target_vocabulary_size) {
    constexpr std::size_t maximum_vocabulary_size = 65536;
    const std::size_t base_size = kByteVocabularySize + special_tokens().size();
    if (target_vocabulary_size < base_size ||
        target_vocabulary_size > maximum_vocabulary_size) {
        throw std::invalid_argument("BPE vocabulary size must be between 264 and 65536");
    }

    BpeTokenizer tokenizer;
    std::vector<std::vector<std::uint32_t>> sequences;
    sequences.reserve(documents.size());

    for (const std::string& document : documents) {
        std::string payload;
        std::size_t cursor = 0;
        while (cursor < document.size()) {
            std::size_t special_start = std::string::npos;
            std::size_t special_length = 0;
            for (const std::string& marker : special_tokens()) {
                const std::size_t found = document.find(marker, cursor);
                if (found != std::string::npos &&
                    (special_start == std::string::npos || found < special_start)) {
                    special_start = found;
                    special_length = marker.size();
                }
            }
            if (special_start == std::string::npos) {
                payload.append(document, cursor, std::string::npos);
                break;
            }
            payload.append(document, cursor, special_start - cursor);
            cursor = special_start + special_length;
        }

        if (payload.empty()) {
            continue;
        }
        std::vector<std::uint32_t> sequence;
        sequence.reserve(payload.size());
        for (const unsigned char byte : payload) {
            sequence.push_back(byte);
        }
        sequences.push_back(std::move(sequence));
    }

    const std::size_t maximum_merges = target_vocabulary_size - base_size;
    for (std::size_t merge_index = 0; merge_index < maximum_merges; ++merge_index) {
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::size_t> pair_counts;
        for (const auto& sequence : sequences) {
            for (std::size_t index = 0; index + 1 < sequence.size(); ++index) {
                const std::uint32_t left = sequence[index];
                const std::uint32_t right = sequence[index + 1];
                if (tokenizer.token_bytes_[left].size() +
                        tokenizer.token_bytes_[right].size() <= kMaximumTokenBytes) {
                    ++pair_counts[{left, right}];
                }
            }
        }
        if (pair_counts.empty()) {
            break;
        }

        auto best_pair = pair_counts.begin();
        for (auto current = std::next(pair_counts.begin()); current != pair_counts.end(); ++current) {
            if (current->second > best_pair->second) {
                best_pair = current;
            }
        }
        if (best_pair->second < 2) {
            break;
        }

        const auto pair = best_pair->first;
        const std::uint32_t merged_id =
            static_cast<std::uint32_t>(tokenizer.token_bytes_.size());
        tokenizer.merges_.push_back(pair);
        tokenizer.token_bytes_.push_back(
            tokenizer.token_bytes_[pair.first] + tokenizer.token_bytes_[pair.second]);
        for (auto& sequence : sequences) {
            sequence = merge_symbols(sequence, pair, merged_id);
        }
    }
    return tokenizer;
}

std::uint32_t BpeTokenizer::vocabulary_size() const noexcept {
    return static_cast<std::uint32_t>(token_bytes_.size() + special_tokens().size());
}

std::uint32_t BpeTokenizer::special_token_id(std::string_view token) const {
    const auto& tokens = special_tokens();
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        if (token == tokens[index]) {
            return static_cast<std::uint32_t>(token_bytes_.size() + index);
        }
    }
    throw std::invalid_argument("unknown tokenizer special token");
}

bool BpeTokenizer::contains_special_token(std::string_view text) const {
    for (const std::string& token : special_tokens()) {
        if (text.find(token) != std::string_view::npos) {
            return true;
        }
    }
    return false;
}

void BpeTokenizer::encode_segment(
    std::string_view text,
    std::vector<std::uint32_t>& output) const {
    std::vector<std::uint32_t> symbols;
    symbols.reserve(text.size());
    for (const unsigned char byte : text) {
        symbols.push_back(byte);
    }
    for (std::size_t index = 0; index < merges_.size(); ++index) {
        symbols = merge_symbols(
            symbols, merges_[index],
            static_cast<std::uint32_t>(kByteVocabularySize + index));
    }
    output.insert(output.end(), symbols.begin(), symbols.end());
}

std::vector<std::uint32_t> BpeTokenizer::encode(std::string_view text) const {
    std::vector<std::uint32_t> output;
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        std::size_t special_start = std::string_view::npos;
        std::size_t special_index = 0;
        for (std::size_t index = 0; index < special_tokens().size(); ++index) {
            const std::string& marker = special_tokens()[index];
            const std::size_t found = text.find(marker, cursor);
            if (found != std::string_view::npos &&
                (special_start == std::string_view::npos || found < special_start)) {
                special_start = found;
                special_index = index;
            }
        }
        if (special_start == std::string_view::npos) {
            encode_segment(text.substr(cursor), output);
            break;
        }
        encode_segment(text.substr(cursor, special_start - cursor), output);
        output.push_back(
            static_cast<std::uint32_t>(token_bytes_.size() + special_index));
        cursor = special_start + special_tokens()[special_index].size();
    }
    return output;
}

std::string BpeTokenizer::decode(const std::vector<std::uint32_t>& tokens) const {
    std::string output;
    for (const std::uint32_t token : tokens) {
        if (token < token_bytes_.size()) {
            output.append(token_bytes_[token]);
            continue;
        }
        const std::size_t special_index = token - token_bytes_.size();
        if (special_index >= special_tokens().size()) {
            throw std::invalid_argument("token ID is outside the tokenizer vocabulary");
        }
        output.append(special_tokens()[special_index]);
    }
    return output;
}

void BpeTokenizer::save(const std::filesystem::path& path) const {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("cannot open tokenizer file for writing: " + path.string());
    }
    output.write(kTokenizerMagic, sizeof(kTokenizerMagic) - 1);
    write_u32(output, kTokenizerVersion);
    write_u32(output, static_cast<std::uint32_t>(merges_.size()));
    for (const auto& merge : merges_) {
        write_u32(output, merge.first);
        write_u32(output, merge.second);
    }
    if (!output) {
        throw std::runtime_error("failed while writing tokenizer file: " + path.string());
    }
}

BpeTokenizer BpeTokenizer::load(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open tokenizer file: " + path.string());
    }
    char magic[sizeof(kTokenizerMagic) - 1]{};
    input.read(magic, sizeof(magic));
    if (!input || std::string_view(magic, sizeof(magic)) !=
                      std::string_view(kTokenizerMagic, sizeof(kTokenizerMagic) - 1)) {
        throw std::runtime_error("invalid tokenizer file header");
    }
    if (read_u32(input) != kTokenizerVersion) {
        throw std::runtime_error("unsupported tokenizer file version");
    }

    const std::uint32_t merge_count = read_u32(input);
    if (merge_count > 65536 - kByteVocabularySize - special_tokens().size()) {
        throw std::runtime_error("tokenizer merge count exceeds the supported vocabulary size");
    }
    BpeTokenizer tokenizer;
    tokenizer.merges_.reserve(merge_count);
    for (std::uint32_t index = 0; index < merge_count; ++index) {
        const std::uint32_t left = read_u32(input);
        const std::uint32_t right = read_u32(input);
        if (left >= tokenizer.token_bytes_.size() ||
            right >= tokenizer.token_bytes_.size()) {
            throw std::runtime_error("tokenizer merge references an unknown symbol");
        }
        tokenizer.merges_.emplace_back(left, right);
        tokenizer.token_bytes_.push_back(
            tokenizer.token_bytes_[left] + tokenizer.token_bytes_[right]);
    }
    if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("tokenizer file contains unexpected trailing data");
    }
    return tokenizer;
}

}  // namespace tinyllm
