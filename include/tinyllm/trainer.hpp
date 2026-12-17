#pragma once

#include "tinyllm/model.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace tinyllm {

class Trainer {
public:
    explicit Trainer(Model& model);

    double train_step(const std::vector<std::uint32_t>& sample, float learning_rate);
    double evaluate(const std::vector<std::uint32_t>& sample) const;
    void save_optimizer_state(const std::filesystem::path& path) const;
    void load_optimizer_state(const std::filesystem::path& path);

private:
    struct ForwardPass;

    Model& model_;
    std::vector<std::vector<float>> first_moment_;
    std::vector<std::vector<float>> second_moment_;
    std::size_t optimizer_step_ = 0;
    ForwardPass forward_with_cache(const std::vector<std::uint32_t>& tokens) const;
    double loss_for(
        const ForwardPass& pass,
        const std::vector<std::uint32_t>& sample) const;
};

}  // namespace tinyllm
