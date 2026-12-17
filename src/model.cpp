#include "tinyllm/model.hpp"
#include "tinyllm/compute.hpp"

#ifdef TINYLLM_WITH_OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace tinyllm {
namespace {

constexpr char kCheckpointMagic[] = "TLMODEL1";
constexpr std::uint32_t kCheckpointVersion = 1;
constexpr std::uint64_t kMaxParameterCount = 50'000'000;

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
        throw std::runtime_error("checkpoint is truncated");
    }
    return static_cast<std::uint32_t>(bytes[0]) |
           (static_cast<std::uint32_t>(bytes[1]) << 8U) |
           (static_cast<std::uint32_t>(bytes[2]) << 16U) |
           (static_cast<std::uint32_t>(bytes[3]) << 24U);
}

void write_float_vector(std::ostream& output, const std::vector<float>& values) {
    for (const float value : values) {
        std::uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(value), "unexpected float size");
        std::memcpy(&bits, &value, sizeof(bits));
        write_u32(output, bits);
    }
}

void read_float_vector(std::istream& input, std::vector<float>& values) {
    for (float& value : values) {
        const std::uint32_t bits = read_u32(input);
        std::memcpy(&value, &bits, sizeof(value));
        if (!std::isfinite(value)) {
            throw std::runtime_error("checkpoint contains a non-finite weight");
        }
    }
}

void normalize_rows(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t width,
    const std::vector<float>& scale,
    const std::vector<float>& bias,
    std::vector<float>& output) {
    constexpr float epsilon = 1.0e-5F;
    output.resize(row_count * width);
    for (std::size_t row = 0; row < row_count; ++row) {
        const std::size_t offset = row * width;
        float mean = 0.0F;
        for (std::size_t column = 0; column < width; ++column) {
            mean += input[offset + column];
        }
        mean /= static_cast<float>(width);

        float variance = 0.0F;
        for (std::size_t column = 0; column < width; ++column) {
            const float delta = input[offset + column] - mean;
            variance += delta * delta;
        }
        variance /= static_cast<float>(width);
        const float inverse_stddev = 1.0F / std::sqrt(variance + epsilon);
        for (std::size_t column = 0; column < width; ++column) {
            output[offset + column] =
                (input[offset + column] - mean) * inverse_stddev * scale[column] +
                bias[column];
        }
    }
}

void linear_rows(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    std::size_t output_width,
    std::vector<float>& output) {
    if (try_linear_forward(
            input, row_count, input_width, weights, bias, output_width, output)) {
        return;
    }
    output.assign(row_count * output_width, 0.0F);
#ifdef TINYLLM_WITH_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t row_index = 0;
         row_index < static_cast<std::ptrdiff_t>(row_count);
         ++row_index) {
        const std::size_t row = static_cast<std::size_t>(row_index);
        for (std::size_t column = 0; column < output_width; ++column) {
            float value = bias[column];
            const std::size_t weight_offset = column * input_width;
            const std::size_t input_offset = row * input_width;
            for (std::size_t inner = 0; inner < input_width; ++inner) {
                value += input[input_offset + inner] * weights[weight_offset + inner];
            }
            output[row * output_width + column] = value;
        }
    }
}

void initialize_matrix(
    std::vector<float>& weights,
    std::size_t input_width,
    std::size_t output_width,
    std::mt19937& random) {
    const float limit = std::sqrt(
        6.0F / static_cast<float>(input_width + output_width));
    std::uniform_real_distribution<float> distribution(-limit, limit);
    for (float& weight : weights) {
        weight = distribution(random);
    }
}

}  // namespace

Model::Model(ModelConfig config, std::uint32_t seed) : config_(config) {
    validate_config();

    const std::size_t vocab = config_.vocab_size;
    const std::size_t context = config_.context_size;
    const std::size_t width = config_.embedding_dim;
    const std::size_t hidden = width * 4;

    token_embeddings_.resize(vocab * width);
    position_embeddings_.resize(context * width);
    layers_.resize(config_.layer_count);
    final_norm_scale_.resize(width);
    final_norm_bias_.resize(width);
    output_weights_.resize(vocab * width);
    output_bias_.resize(vocab);

    for (Layer& layer : layers_) {
        layer.attention_norm_scale.resize(width);
        layer.attention_norm_bias.resize(width);
        layer.qkv_weights.resize(3 * width * width);
        layer.qkv_bias.resize(3 * width);
        layer.attention_output_weights.resize(width * width);
        layer.attention_output_bias.resize(width);
        layer.feed_forward_norm_scale.resize(width);
        layer.feed_forward_norm_bias.resize(width);
        layer.feed_forward_up_weights.resize(hidden * width);
        layer.feed_forward_up_bias.resize(hidden);
        layer.feed_forward_down_weights.resize(width * hidden);
        layer.feed_forward_down_bias.resize(width);
    }

    initialize(seed);
}

const ModelConfig& Model::config() const noexcept {
    return config_;
}

std::vector<std::vector<float>*> Model::parameter_tensors() {
    std::vector<std::vector<float>*> parameters{
        &token_embeddings_,
        &position_embeddings_,
    };
    for (Layer& layer : layers_) {
        parameters.insert(parameters.end(), {
            &layer.attention_norm_scale,
            &layer.attention_norm_bias,
            &layer.qkv_weights,
            &layer.qkv_bias,
            &layer.attention_output_weights,
            &layer.attention_output_bias,
            &layer.feed_forward_norm_scale,
            &layer.feed_forward_norm_bias,
            &layer.feed_forward_up_weights,
            &layer.feed_forward_up_bias,
            &layer.feed_forward_down_weights,
            &layer.feed_forward_down_bias,
        });
    }
    parameters.insert(parameters.end(), {
        &final_norm_scale_,
        &final_norm_bias_,
        &output_weights_,
        &output_bias_,
    });
    return parameters;
}

void Model::validate_config() const {
    if (config_.vocab_size < 2 || config_.vocab_size > 65536 ||
        config_.context_size == 0 || config_.context_size > 4096 ||
        config_.embedding_dim == 0 || config_.embedding_dim > 1024 ||
        config_.attention_heads == 0 || config_.attention_heads > 32 ||
        config_.embedding_dim % config_.attention_heads != 0 ||
        config_.layer_count == 0 || config_.layer_count > 16) {
        throw std::invalid_argument("invalid or unsupported model configuration");
    }

    const std::uint64_t width = config_.embedding_dim;
    const std::uint64_t vocab = config_.vocab_size;
    const std::uint64_t layers = config_.layer_count;
    const std::uint64_t context = config_.context_size;
    const std::uint64_t parameters =
        vocab * width + context * width +
        layers * (12 * width * width + 13 * width) + vocab * width + vocab + 2 * width;
    if (parameters > kMaxParameterCount) {
        throw std::invalid_argument("model configuration exceeds the 50M parameter limit");
    }
}

void Model::initialize(std::uint32_t seed) {
    std::mt19937 random(seed);
    std::uniform_real_distribution<float> embedding_distribution(-0.02F, 0.02F);
    for (float& value : token_embeddings_) {
        value = embedding_distribution(random);
    }
    for (float& value : position_embeddings_) {
        value = embedding_distribution(random);
    }

    const std::size_t width = config_.embedding_dim;
    const std::size_t hidden = width * 4;
    for (Layer& layer : layers_) {
        std::fill(layer.attention_norm_scale.begin(), layer.attention_norm_scale.end(), 1.0F);
        std::fill(layer.attention_norm_bias.begin(), layer.attention_norm_bias.end(), 0.0F);
        initialize_matrix(layer.qkv_weights, width, width * 3, random);
        std::fill(layer.qkv_bias.begin(), layer.qkv_bias.end(), 0.0F);
        initialize_matrix(layer.attention_output_weights, width, width, random);
        std::fill(layer.attention_output_bias.begin(), layer.attention_output_bias.end(), 0.0F);
        std::fill(layer.feed_forward_norm_scale.begin(), layer.feed_forward_norm_scale.end(), 1.0F);
        std::fill(layer.feed_forward_norm_bias.begin(), layer.feed_forward_norm_bias.end(), 0.0F);
        initialize_matrix(layer.feed_forward_up_weights, width, hidden, random);
        std::fill(layer.feed_forward_up_bias.begin(), layer.feed_forward_up_bias.end(), 0.0F);
        initialize_matrix(layer.feed_forward_down_weights, hidden, width, random);
        std::fill(layer.feed_forward_down_bias.begin(), layer.feed_forward_down_bias.end(), 0.0F);
    }
    std::fill(final_norm_scale_.begin(), final_norm_scale_.end(), 1.0F);
    std::fill(final_norm_bias_.begin(), final_norm_bias_.end(), 0.0F);
    initialize_matrix(output_weights_, width, config_.vocab_size, random);
    std::fill(output_bias_.begin(), output_bias_.end(), 0.0F);
}

std::vector<float> Model::forward(const std::vector<std::uint32_t>& tokens) const {
    if (tokens.empty() || tokens.size() > config_.context_size) {
        throw std::invalid_argument("input token count must be within the model context");
    }
    for (const std::uint32_t token : tokens) {
        if (token >= config_.vocab_size) {
            throw std::invalid_argument("input contains a token outside the vocabulary");
        }
    }

    const std::size_t sequence = tokens.size();
    const std::size_t width = config_.embedding_dim;
    const std::size_t head_count = config_.attention_heads;
    const std::size_t head_width = width / head_count;
    const std::size_t hidden = width * 4;

    std::vector<float> state(sequence * width);
    for (std::size_t position = 0; position < sequence; ++position) {
        const std::size_t token_offset = static_cast<std::size_t>(tokens[position]) * width;
        const std::size_t position_offset = position * width;
        for (std::size_t channel = 0; channel < width; ++channel) {
            state[position_offset + channel] =
                token_embeddings_[token_offset + channel] +
                position_embeddings_[position_offset + channel];
        }
    }

    for (const Layer& layer : layers_) {
        std::vector<float> normalized;
        normalize_rows(
            state, sequence, width, layer.attention_norm_scale,
            layer.attention_norm_bias, normalized);

        std::vector<float> qkv;
        linear_rows(
            normalized, sequence, width, layer.qkv_weights, layer.qkv_bias,
            3 * width, qkv);
        std::vector<float> attention(sequence * width, 0.0F);
        const float score_scale = 1.0F / std::sqrt(static_cast<float>(head_width));
        for (std::size_t head = 0; head < head_count; ++head) {
            const std::size_t head_offset = head * head_width;
            for (std::size_t position = 0; position < sequence; ++position) {
                std::vector<float> scores(position + 1);
                float maximum = -std::numeric_limits<float>::infinity();
                for (std::size_t key_position = 0; key_position <= position; ++key_position) {
                    float score = 0.0F;
                    const std::size_t query_offset = position * 3 * width + head_offset;
                    const std::size_t key_offset = key_position * 3 * width + width + head_offset;
                    for (std::size_t channel = 0; channel < head_width; ++channel) {
                        score += qkv[query_offset + channel] * qkv[key_offset + channel];
                    }
                    score *= score_scale;
                    scores[key_position] = score;
                    maximum = std::max(maximum, score);
                }
                float denominator = 0.0F;
                for (float& score : scores) {
                    score = std::exp(score - maximum);
                    denominator += score;
                }
                for (std::size_t key_position = 0; key_position <= position; ++key_position) {
                    const float probability = scores[key_position] / denominator;
                    const std::size_t value_offset =
                        key_position * 3 * width + 2 * width + head_offset;
                    const std::size_t output_offset = position * width + head_offset;
                    for (std::size_t channel = 0; channel < head_width; ++channel) {
                        attention[output_offset + channel] +=
                            probability * qkv[value_offset + channel];
                    }
                }
            }
        }

        std::vector<float> projected_attention;
        linear_rows(
            attention, sequence, width, layer.attention_output_weights,
            layer.attention_output_bias, width, projected_attention);
        for (std::size_t i = 0; i < state.size(); ++i) {
            state[i] += projected_attention[i];
        }

        normalize_rows(
            state, sequence, width, layer.feed_forward_norm_scale,
            layer.feed_forward_norm_bias, normalized);
        std::vector<float> feed_forward;
        linear_rows(
            normalized, sequence, width, layer.feed_forward_up_weights,
            layer.feed_forward_up_bias, hidden, feed_forward);
        for (float& value : feed_forward) {
            value = 0.5F * value *
                    (1.0F + std::tanh(0.7978845608F *
                                      (value + 0.044715F * value * value * value)));
        }
        std::vector<float> projected_feed_forward;
        linear_rows(
            feed_forward, sequence, hidden, layer.feed_forward_down_weights,
            layer.feed_forward_down_bias, width, projected_feed_forward);
        for (std::size_t i = 0; i < state.size(); ++i) {
            state[i] += projected_feed_forward[i];
        }
    }

    std::vector<float> normalized;
    normalize_rows(
        state, sequence, width, final_norm_scale_, final_norm_bias_, normalized);
    std::vector<float> all_logits;
    linear_rows(
        normalized, sequence, width, output_weights_, output_bias_,
        config_.vocab_size, all_logits);
    const auto last_row = all_logits.end() - config_.vocab_size;
    std::vector<float> logits(last_row, all_logits.end());
    return logits;
}

std::vector<std::uint32_t> Model::generate(
    const std::vector<std::uint32_t>& prompt,
    std::size_t new_token_count,
    float temperature,
    std::size_t top_k,
    std::uint32_t seed) const {
    if (prompt.empty()) {
        throw std::invalid_argument("prompt must not be empty");
    }
    if (temperature < 0.0F || !std::isfinite(temperature)) {
        throw std::invalid_argument("temperature must be finite and non-negative");
    }

    std::vector<std::uint32_t> result = prompt;
    std::mt19937 random(seed);
    for (std::size_t generated = 0; generated < new_token_count; ++generated) {
        const std::size_t begin =
            result.size() > config_.context_size ? result.size() - config_.context_size : 0;
        std::vector<std::uint32_t> context;
        context.reserve(result.size() - begin);
        for (std::size_t i = begin; i < result.size(); ++i) {
            context.push_back(result[i]);
        }
        std::vector<float> logits = forward(context);

        std::vector<std::size_t> candidates(logits.size());
        std::iota(candidates.begin(), candidates.end(), 0);
        if (top_k > 0 && top_k < candidates.size()) {
            std::partial_sort(
                candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(top_k),
                candidates.end(), [&logits](std::size_t a, std::size_t b) {
                    return logits[a] > logits[b];
                });
            candidates.resize(top_k);
        } else {
            std::sort(candidates.begin(), candidates.end(), [&logits](std::size_t a, std::size_t b) {
                return logits[a] > logits[b];
            });
        }

        std::size_t next_token = candidates.front();
        if (temperature > 0.0F) {
            const float maximum = logits[next_token];
            std::vector<double> weights;
            weights.reserve(candidates.size());
            for (const std::size_t candidate : candidates) {
                weights.push_back(std::exp(
                    static_cast<double>((logits[candidate] - maximum) / temperature)));
            }
            std::discrete_distribution<std::size_t> distribution(weights.begin(), weights.end());
            next_token = candidates[distribution(random)];
        }
        if (next_token >= config_.vocab_size) {
            throw std::runtime_error("generated token is outside the model vocabulary");
        }
        result.push_back(static_cast<std::uint32_t>(next_token));
    }
    return result;
}

void Model::save(const std::filesystem::path& path) const {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("cannot open checkpoint for writing: " + path.string());
    }
    output.write(kCheckpointMagic, sizeof(kCheckpointMagic) - 1);
    write_u32(output, kCheckpointVersion);
    write_u32(output, config_.vocab_size);
    write_u32(output, config_.context_size);
    write_u32(output, config_.embedding_dim);
    write_u32(output, config_.attention_heads);
    write_u32(output, config_.layer_count);

    write_float_vector(output, token_embeddings_);
    write_float_vector(output, position_embeddings_);
    for (const Layer& layer : layers_) {
        write_float_vector(output, layer.attention_norm_scale);
        write_float_vector(output, layer.attention_norm_bias);
        write_float_vector(output, layer.qkv_weights);
        write_float_vector(output, layer.qkv_bias);
        write_float_vector(output, layer.attention_output_weights);
        write_float_vector(output, layer.attention_output_bias);
        write_float_vector(output, layer.feed_forward_norm_scale);
        write_float_vector(output, layer.feed_forward_norm_bias);
        write_float_vector(output, layer.feed_forward_up_weights);
        write_float_vector(output, layer.feed_forward_up_bias);
        write_float_vector(output, layer.feed_forward_down_weights);
        write_float_vector(output, layer.feed_forward_down_bias);
    }
    write_float_vector(output, final_norm_scale_);
    write_float_vector(output, final_norm_bias_);
    write_float_vector(output, output_weights_);
    write_float_vector(output, output_bias_);
    if (!output) {
        throw std::runtime_error("failed while writing checkpoint: " + path.string());
    }
}

Model Model::load(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open checkpoint: " + path.string());
    }

    char magic[sizeof(kCheckpointMagic) - 1]{};
    input.read(magic, sizeof(magic));
    if (!input || std::memcmp(magic, kCheckpointMagic, sizeof(magic)) != 0) {
        throw std::runtime_error("invalid checkpoint header");
    }
    if (read_u32(input) != kCheckpointVersion) {
        throw std::runtime_error("unsupported checkpoint version");
    }

    ModelConfig config;
    config.vocab_size = read_u32(input);
    config.context_size = read_u32(input);
    config.embedding_dim = read_u32(input);
    config.attention_heads = read_u32(input);
    config.layer_count = read_u32(input);
    Model model(config, 0);

    read_float_vector(input, model.token_embeddings_);
    read_float_vector(input, model.position_embeddings_);
    for (Layer& layer : model.layers_) {
        read_float_vector(input, layer.attention_norm_scale);
        read_float_vector(input, layer.attention_norm_bias);
        read_float_vector(input, layer.qkv_weights);
        read_float_vector(input, layer.qkv_bias);
        read_float_vector(input, layer.attention_output_weights);
        read_float_vector(input, layer.attention_output_bias);
        read_float_vector(input, layer.feed_forward_norm_scale);
        read_float_vector(input, layer.feed_forward_norm_bias);
        read_float_vector(input, layer.feed_forward_up_weights);
        read_float_vector(input, layer.feed_forward_up_bias);
        read_float_vector(input, layer.feed_forward_down_weights);
        read_float_vector(input, layer.feed_forward_down_bias);
    }
    read_float_vector(input, model.final_norm_scale_);
    read_float_vector(input, model.final_norm_bias_);
    read_float_vector(input, model.output_weights_);
    read_float_vector(input, model.output_bias_);
    if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("checkpoint contains unexpected trailing data");
    }
    return model;
}

std::vector<std::uint8_t> encode_bytes(const std::string& text) {
    return std::vector<std::uint8_t>(text.begin(), text.end());
}

std::string decode_bytes(const std::vector<std::uint8_t>& tokens) {
    return std::string(tokens.begin(), tokens.end());
}

}  // namespace tinyllm
