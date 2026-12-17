#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace tinyllm {

class Trainer;

struct ModelConfig {
    std::uint32_t vocab_size = 256;
    std::uint32_t context_size = 128;
    std::uint32_t embedding_dim = 64;
    std::uint32_t attention_heads = 4;
    std::uint32_t layer_count = 2;
};

class Model {
public:
    explicit Model(ModelConfig config = {}, std::uint32_t seed = 42);

    const ModelConfig& config() const noexcept;
    std::vector<float> forward(const std::vector<std::uint32_t>& tokens) const;
    std::vector<std::uint32_t> generate(
        const std::vector<std::uint32_t>& prompt,
        std::size_t new_token_count,
        float temperature = 0.8F,
        std::size_t top_k = 40,
        std::uint32_t seed = 42) const;

    void save(const std::filesystem::path& path) const;
    static Model load(const std::filesystem::path& path);

private:
    friend class Trainer;

    struct Layer {
        std::vector<float> attention_norm_scale;
        std::vector<float> attention_norm_bias;
        std::vector<float> qkv_weights;
        std::vector<float> qkv_bias;
        std::vector<float> attention_output_weights;
        std::vector<float> attention_output_bias;
        std::vector<float> feed_forward_norm_scale;
        std::vector<float> feed_forward_norm_bias;
        std::vector<float> feed_forward_up_weights;
        std::vector<float> feed_forward_up_bias;
        std::vector<float> feed_forward_down_weights;
        std::vector<float> feed_forward_down_bias;
    };

    ModelConfig config_;
    std::vector<float> token_embeddings_;
    std::vector<float> position_embeddings_;
    std::vector<Layer> layers_;
    std::vector<float> final_norm_scale_;
    std::vector<float> final_norm_bias_;
    std::vector<float> output_weights_;
    std::vector<float> output_bias_;

    void validate_config() const;
    void initialize(std::uint32_t seed);
    std::vector<std::vector<float>*> parameter_tensors();
};

std::vector<std::uint8_t> encode_bytes(const std::string& text);
std::string decode_bytes(const std::vector<std::uint8_t>& tokens);

}  // namespace tinyllm
