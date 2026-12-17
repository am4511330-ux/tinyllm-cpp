#pragma once

#include <cstdint>
#include <vector>

namespace tinyllm {

struct CorpusSplit {
    std::vector<std::vector<std::uint8_t>> training_documents;
    std::vector<std::vector<std::uint8_t>> validation_documents;
    std::size_t duplicate_documents_removed = 0;
};

CorpusSplit split_documents(
    const std::vector<std::uint8_t>& corpus,
    std::uint32_t seed);

}  // namespace tinyllm
