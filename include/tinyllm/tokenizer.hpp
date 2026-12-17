#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tinyllm {

class BpeTokenizer {
public:
    BpeTokenizer();

    static BpeTokenizer train(
        const std::vector<std::string>& documents,
        std::size_t target_vocabulary_size);
    static BpeTokenizer load(const std::filesystem::path& path);

    std::uint32_t vocabulary_size() const noexcept;
    std::uint32_t special_token_id(std::string_view token) const;
    bool contains_special_token(std::string_view text) const;
    std::vector<std::uint32_t> encode(std::string_view text) const;
    std::string decode(const std::vector<std::uint32_t>& tokens) const;
    void save(const std::filesystem::path& path) const;

    static const std::vector<std::string>& special_tokens();

private:
    std::vector<std::string> token_bytes_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> merges_;

    void encode_segment(std::string_view text, std::vector<std::uint32_t>& output) const;
};

}  // namespace tinyllm
