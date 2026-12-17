#include "tinyllm/trainer.hpp"
#include "tinyllm/compute.hpp"

#ifdef TINYLLM_WITH_OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace tinyllm {
namespace {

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

std::vector<float> layer_norm_backward(
    const std::vector<float>& input,
    const std::vector<float>& scale,
    const std::vector<float>& output_gradient,
    std::size_t row_count,
    std::size_t width,
    std::vector<float>& scale_gradient,
    std::vector<float>& bias_gradient) {
    constexpr float epsilon = 1.0e-5F;
    std::vector<float> input_gradient(row_count * width, 0.0F);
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
        float gradient_sum = 0.0F;
        float normalized_gradient_sum = 0.0F;
        std::vector<float> normalized(width);
        std::vector<float> scaled_gradient(width);
        for (std::size_t column = 0; column < width; ++column) {
            normalized[column] = (input[offset + column] - mean) * inverse_stddev;
            const float gradient = output_gradient[offset + column];
            scale_gradient[column] += gradient * normalized[column];
            bias_gradient[column] += gradient;
            scaled_gradient[column] = gradient * scale[column];
            gradient_sum += scaled_gradient[column];
            normalized_gradient_sum += scaled_gradient[column] * normalized[column];
        }
        for (std::size_t column = 0; column < width; ++column) {
            input_gradient[offset + column] =
                inverse_stddev / static_cast<float>(width) *
                (static_cast<float>(width) * scaled_gradient[column] - gradient_sum -
                 normalized[column] * normalized_gradient_sum);
        }
    }
    return input_gradient;
}

std::vector<float> linear_backward(
    const std::vector<float>& input,
    std::size_t row_count,
    std::size_t input_width,
    const std::vector<float>& weights,
    std::size_t output_width,
    const std::vector<float>& output_gradient,
    std::vector<float>& weight_gradient,
    std::vector<float>& bias_gradient) {
    std::vector<float> input_gradient;
    if (try_linear_backward(
            input, row_count, input_width, weights, output_width, output_gradient,
            weight_gradient, bias_gradient, input_gradient)) {
        return input_gradient;
    }
    input_gradient.assign(row_count * input_width, 0.0F);
    for (std::size_t row = 0; row < row_count; ++row) {
        for (std::size_t output = 0; output < output_width; ++output) {
            const float gradient = output_gradient[row * output_width + output];
            const std::size_t weight_offset = output * input_width;
            for (std::size_t input_index = 0; input_index < input_width; ++input_index) {
                weight_gradient[weight_offset + input_index] +=
                    gradient * input[row * input_width + input_index];
                input_gradient[row * input_width + input_index] +=
                    gradient * weights[weight_offset + input_index];
            }
            bias_gradient[output] += gradient;
        }
    }
    return input_gradient;
}

float gelu_derivative(float value) {
    constexpr float coefficient = 0.7978845608F;
    constexpr float cubic = 0.044715F;
    const float value_squared = value * value;
    const float inner = coefficient * (value + cubic * value_squared * value);
    const float tanh_inner = std::tanh(inner);
    return 0.5F * (1.0F + tanh_inner) +
           0.5F * value * (1.0F - tanh_inner * tanh_inner) *
               coefficient * (1.0F + 3.0F * cubic * value_squared);
}

double cross_entropy(
    const std::vector<float>& logits,
    std::size_t sequence,
    std::size_t vocabulary,
    const std::vector<std::uint32_t>& sample) {
    double loss = 0.0;
    for (std::size_t position = 0; position < sequence; ++position) {
        const std::size_t offset = position * vocabulary;
        const float maximum = *std::max_element(
            logits.begin() + static_cast<std::ptrdiff_t>(offset),
            logits.begin() + static_cast<std::ptrdiff_t>(offset + vocabulary));
        double exponential_sum = 0.0;
        for (std::size_t token = 0; token < vocabulary; ++token) {
            exponential_sum += std::exp(
                static_cast<double>(logits[offset + token] - maximum));
        }
        const std::size_t target = sample[position + 1];
        loss += std::log(exponential_sum) + maximum - logits[offset + target];
    }
    return loss / static_cast<double>(sequence);
}

}  // namespace

struct Trainer::ForwardPass {
    struct LayerCache {
        std::vector<float> input;
        std::vector<float> normalized_attention;
        std::vector<float> qkv;
        std::vector<float> attention_probabilities;
        std::vector<float> attention_output;
        std::vector<float> after_attention;
        std::vector<float> normalized_feed_forward;
        std::vector<float> feed_forward_pre_activation;
        std::vector<float> feed_forward_activated;
    };

    std::size_t sequence = 0;
    std::vector<std::uint32_t> tokens;
    std::vector<LayerCache> layers;
    std::vector<float> final_input;
    std::vector<float> final_normalized;
    std::vector<float> logits;
};

Trainer::Trainer(Model& model) : model_(model) {
    const auto parameters = model_.parameter_tensors();
    first_moment_.reserve(parameters.size());
    second_moment_.reserve(parameters.size());
    for (const auto* parameter : parameters) {
        first_moment_.emplace_back(parameter->size(), 0.0F);
        second_moment_.emplace_back(parameter->size(), 0.0F);
    }
}

namespace {

    constexpr char kAdamMagic[] = "TLADAM01";
    constexpr std::uint32_t kAdamVersion = 1;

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
            throw std::runtime_error("AdamW state file is truncated");
        }
        return static_cast<std::uint32_t>(bytes[0]) |
               (static_cast<std::uint32_t>(bytes[1]) << 8U) |
               (static_cast<std::uint32_t>(bytes[2]) << 16U) |
               (static_cast<std::uint32_t>(bytes[3]) << 24U);
    }

    void write_u64(std::ostream& output, std::uint64_t value) {
        write_u32(output, static_cast<std::uint32_t>(value & 0xFFFFFFFFU));
        write_u32(output, static_cast<std::uint32_t>((value >> 32U) & 0xFFFFFFFFU));
    }

    std::uint64_t read_u64(std::istream& input) {
        const std::uint64_t low = read_u32(input);
        const std::uint64_t high = read_u32(input);
        return low | (high << 32U);
    }

    void write_float_vector(std::ostream& output, const std::vector<float>& values) {
        for (const float value : values) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            write_u32(output, bits);
        }
    }

    void read_float_vector(std::istream& input, std::vector<float>& values) {
        for (float& value : values) {
            const std::uint32_t bits = read_u32(input);
            std::memcpy(&value, &bits, sizeof(value));
            if (!std::isfinite(value)) {
                throw std::runtime_error("AdamW state contains a non-finite moment");
            }
        }
    }

    }  // namespace

    void Trainer::save_optimizer_state(const std::filesystem::path& path) const {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        if (!output) {
            throw std::runtime_error(
                "cannot open AdamW state file for writing: " + path.string());
        }
        output.write(kAdamMagic, sizeof(kAdamMagic) - 1);
        write_u32(output, kAdamVersion);
        write_u64(output, static_cast<std::uint64_t>(optimizer_step_));
        write_u32(output, static_cast<std::uint32_t>(first_moment_.size()));
        for (std::size_t index = 0; index < first_moment_.size(); ++index) {
            write_u32(output, static_cast<std::uint32_t>(first_moment_[index].size()));
            write_float_vector(output, first_moment_[index]);
            write_float_vector(output, second_moment_[index]);
        }
        if (!output) {
            throw std::runtime_error(
                "failed while writing AdamW state file: " + path.string());
        }
    }

    void Trainer::load_optimizer_state(const std::filesystem::path& path) {
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            throw std::runtime_error(
                "cannot open AdamW state file: " + path.string());
        }
        char magic[sizeof(kAdamMagic) - 1]{};
        input.read(magic, sizeof(magic));
        if (!input || std::memcmp(magic, kAdamMagic, sizeof(magic)) != 0) {
            throw std::runtime_error("invalid AdamW state header");
        }
        if (read_u32(input) != kAdamVersion) {
            throw std::runtime_error("unsupported AdamW state version");
        }
        optimizer_step_ = static_cast<std::size_t>(read_u64(input));
        const std::uint32_t tensor_count = read_u32(input);
        if (tensor_count != first_moment_.size()) {
            throw std::runtime_error(
                "AdamW state tensor count does not match the model");
        }
        for (std::size_t index = 0; index < first_moment_.size(); ++index) {
            const std::uint32_t tensor_size = read_u32(input);
            if (tensor_size != first_moment_[index].size()) {
                throw std::runtime_error(
                    "AdamW state tensor shape does not match the model");
            }
            read_float_vector(input, first_moment_[index]);
            read_float_vector(input, second_moment_[index]);
        }
        if (input.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("AdamW state contains unexpected trailing data");
        }
    }

Trainer::ForwardPass Trainer::forward_with_cache(
    const std::vector<std::uint32_t>& tokens) const {
    if (tokens.empty() || tokens.size() > model_.config_.context_size) {
        throw std::invalid_argument("training sequence exceeds the model context");
    }
    for (const std::uint32_t token : tokens) {
        if (token >= model_.config_.vocab_size) {
            throw std::invalid_argument("training token is outside the model vocabulary");
        }
    }

    const std::size_t sequence = tokens.size();
    const std::size_t width = model_.config_.embedding_dim;
    const std::size_t head_count = model_.config_.attention_heads;
    const std::size_t head_width = width / head_count;
    const std::size_t hidden = width * 4;
    ForwardPass pass;
    pass.sequence = sequence;
    pass.tokens = tokens;
    pass.layers.resize(model_.layers_.size());

    std::vector<float> state(sequence * width);
    for (std::size_t position = 0; position < sequence; ++position) {
        const std::size_t token_offset = static_cast<std::size_t>(tokens[position]) * width;
        const std::size_t position_offset = position * width;
        for (std::size_t channel = 0; channel < width; ++channel) {
            state[position_offset + channel] =
                model_.token_embeddings_[token_offset + channel] +
                model_.position_embeddings_[position_offset + channel];
        }
    }

    const float score_scale = 1.0F / std::sqrt(static_cast<float>(head_width));
    for (std::size_t layer_index = 0; layer_index < model_.layers_.size(); ++layer_index) {
        const Model::Layer& layer = model_.layers_[layer_index];
        ForwardPass::LayerCache& cache = pass.layers[layer_index];
        cache.input = state;
        normalize_rows(
            state, sequence, width, layer.attention_norm_scale,
            layer.attention_norm_bias, cache.normalized_attention);
        linear_rows(
            cache.normalized_attention, sequence, width, layer.qkv_weights,
            layer.qkv_bias, 3 * width, cache.qkv);

        cache.attention_probabilities.assign(
            head_count * sequence * sequence, 0.0F);
        cache.attention_output.assign(sequence * width, 0.0F);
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
                        score += cache.qkv[query_offset + channel] *
                                 cache.qkv[key_offset + channel];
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
                    const std::size_t probability_offset =
                        (head * sequence + position) * sequence + key_position;
                    cache.attention_probabilities[probability_offset] = probability;
                    const std::size_t value_offset =
                        key_position * 3 * width + 2 * width + head_offset;
                    const std::size_t output_offset = position * width + head_offset;
                    for (std::size_t channel = 0; channel < head_width; ++channel) {
                        cache.attention_output[output_offset + channel] +=
                            probability * cache.qkv[value_offset + channel];
                    }
                }
            }
        }

        std::vector<float> projected_attention;
        linear_rows(
            cache.attention_output, sequence, width, layer.attention_output_weights,
            layer.attention_output_bias, width, projected_attention);
        for (std::size_t i = 0; i < state.size(); ++i) {
            state[i] += projected_attention[i];
        }
        cache.after_attention = state;

        normalize_rows(
            state, sequence, width, layer.feed_forward_norm_scale,
            layer.feed_forward_norm_bias, cache.normalized_feed_forward);
        linear_rows(
            cache.normalized_feed_forward, sequence, width,
            layer.feed_forward_up_weights, layer.feed_forward_up_bias,
            hidden, cache.feed_forward_pre_activation);
        cache.feed_forward_activated = cache.feed_forward_pre_activation;
        for (float& value : cache.feed_forward_activated) {
            value = 0.5F * value *
                    (1.0F + std::tanh(0.7978845608F *
                                      (value + 0.044715F * value * value * value)));
        }
        std::vector<float> projected_feed_forward;
        linear_rows(
            cache.feed_forward_activated, sequence, hidden,
            layer.feed_forward_down_weights, layer.feed_forward_down_bias,
            width, projected_feed_forward);
        for (std::size_t i = 0; i < state.size(); ++i) {
            state[i] += projected_feed_forward[i];
        }
    }

    pass.final_input = state;
    normalize_rows(
        state, sequence, width, model_.final_norm_scale_,
        model_.final_norm_bias_, pass.final_normalized);
    linear_rows(
        pass.final_normalized, sequence, width, model_.output_weights_,
        model_.output_bias_, model_.config_.vocab_size, pass.logits);
    return pass;
}

double Trainer::loss_for(
    const ForwardPass& pass,
    const std::vector<std::uint32_t>& sample) const {
    return cross_entropy(
        pass.logits, pass.sequence, model_.config_.vocab_size, sample);
}

double Trainer::evaluate(const std::vector<std::uint32_t>& sample) const {
    if (sample.size() < 2 || sample.size() - 1 > model_.config_.context_size) {
        throw std::invalid_argument(
            "evaluation sample must contain 2..context_size+1 bytes");
    }
    std::vector<std::uint32_t> tokens(sample.begin(), sample.end() - 1);
    return loss_for(forward_with_cache(tokens), sample);
}

double Trainer::train_step(
    const std::vector<std::uint32_t>& sample,
    float learning_rate) {
    if (sample.size() < 2 || sample.size() - 1 > model_.config_.context_size) {
        throw std::invalid_argument(
            "training sample must contain 2..context_size+1 bytes");
    }
    if (!(learning_rate > 0.0F) || !std::isfinite(learning_rate)) {
        throw std::invalid_argument("learning rate must be finite and positive");
    }

    std::vector<std::uint32_t> tokens(sample.begin(), sample.end() - 1);
    ForwardPass pass = forward_with_cache(tokens);
    const double loss = loss_for(pass, sample);
    if (!std::isfinite(loss)) {
        throw std::runtime_error("training loss is not finite");
    }

    const std::size_t sequence = pass.sequence;
    const std::size_t width = model_.config_.embedding_dim;
    const std::size_t vocabulary = model_.config_.vocab_size;
    const std::size_t head_count = model_.config_.attention_heads;
    const std::size_t head_width = width / head_count;
    const std::size_t hidden = width * 4;
    const float score_scale = 1.0F / std::sqrt(static_cast<float>(head_width));

    std::vector<std::vector<float>*> parameters = model_.parameter_tensors();
    std::vector<std::vector<float>> gradients;
    gradients.reserve(parameters.size());
    std::unordered_map<const std::vector<float>*, std::size_t> gradient_index;
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        gradients.emplace_back(parameters[i]->size(), 0.0F);
        gradient_index.emplace(parameters[i], i);
    }
    const auto gradient_for = [&gradient_index, &gradients](
                                  std::vector<float>& parameter) -> std::vector<float>& {
        return gradients[gradient_index.at(&parameter)];
    };

    std::vector<float> logits_gradient(sequence * vocabulary, 0.0F);
    const float loss_scale = 1.0F / static_cast<float>(sequence);
    for (std::size_t position = 0; position < sequence; ++position) {
        const std::size_t offset = position * vocabulary;
        const float maximum = *std::max_element(
            pass.logits.begin() + static_cast<std::ptrdiff_t>(offset),
            pass.logits.begin() + static_cast<std::ptrdiff_t>(offset + vocabulary));
        double denominator = 0.0;
        for (std::size_t token = 0; token < vocabulary; ++token) {
            denominator += std::exp(
                static_cast<double>(pass.logits[offset + token] - maximum));
        }
        for (std::size_t token = 0; token < vocabulary; ++token) {
            logits_gradient[offset + token] = static_cast<float>(
                std::exp(static_cast<double>(pass.logits[offset + token] - maximum)) /
                denominator) * loss_scale;
        }
        logits_gradient[offset + sample[position + 1]] -= loss_scale;
    }

    std::vector<float> final_norm_gradient(sequence * width, 0.0F);
    auto& output_weight_gradient = gradient_for(model_.output_weights_);
    auto& output_bias_gradient = gradient_for(model_.output_bias_);
    for (std::size_t position = 0; position < sequence; ++position) {
        for (std::size_t token = 0; token < vocabulary; ++token) {
            const float gradient = logits_gradient[position * vocabulary + token];
            const std::size_t weight_offset = token * width;
            for (std::size_t channel = 0; channel < width; ++channel) {
                output_weight_gradient[weight_offset + channel] +=
                    gradient * pass.final_normalized[position * width + channel];
                final_norm_gradient[position * width + channel] +=
                    gradient * model_.output_weights_[weight_offset + channel];
            }
            output_bias_gradient[token] += gradient;
        }
    }
    std::vector<float> state_gradient = layer_norm_backward(
        pass.final_input, model_.final_norm_scale_, final_norm_gradient,
        sequence, width, gradient_for(model_.final_norm_scale_),
        gradient_for(model_.final_norm_bias_));

    for (std::size_t reverse_index = model_.layers_.size(); reverse_index > 0; --reverse_index) {
        const std::size_t layer_index = reverse_index - 1;
        Model::Layer& layer = model_.layers_[layer_index];
        const ForwardPass::LayerCache& cache = pass.layers[layer_index];

        std::vector<float> gradient_after_attention = state_gradient;
        std::vector<float> gradient_activated;
        gradient_activated = linear_backward(
            cache.feed_forward_activated, sequence, hidden,
            layer.feed_forward_down_weights, width, state_gradient,
            gradient_for(layer.feed_forward_down_weights),
            gradient_for(layer.feed_forward_down_bias));
        std::vector<float> gradient_pre_activation(gradient_activated.size());
        for (std::size_t i = 0; i < gradient_activated.size(); ++i) {
            gradient_pre_activation[i] =
                gradient_activated[i] * gelu_derivative(cache.feed_forward_pre_activation[i]);
        }
        std::vector<float> gradient_normalized_feed_forward = linear_backward(
            cache.normalized_feed_forward, sequence, width,
            layer.feed_forward_up_weights, hidden, gradient_pre_activation,
            gradient_for(layer.feed_forward_up_weights),
            gradient_for(layer.feed_forward_up_bias));
        std::vector<float> gradient_feed_forward_input = layer_norm_backward(
            cache.after_attention, layer.feed_forward_norm_scale,
            gradient_normalized_feed_forward, sequence, width,
            gradient_for(layer.feed_forward_norm_scale),
            gradient_for(layer.feed_forward_norm_bias));
        for (std::size_t i = 0; i < gradient_after_attention.size(); ++i) {
            gradient_after_attention[i] += gradient_feed_forward_input[i];
        }

        std::vector<float> gradient_attention_output = linear_backward(
            cache.attention_output, sequence, width,
            layer.attention_output_weights, width, gradient_after_attention,
            gradient_for(layer.attention_output_weights),
            gradient_for(layer.attention_output_bias));
        std::vector<float> qkv_gradient(sequence * 3 * width, 0.0F);
        for (std::size_t head = 0; head < head_count; ++head) {
            const std::size_t head_offset = head * head_width;
            for (std::size_t position = 0; position < sequence; ++position) {
                std::vector<float> probability_gradient(position + 1, 0.0F);
                float weighted_probability_gradient = 0.0F;
                for (std::size_t key_position = 0; key_position <= position; ++key_position) {
                    const std::size_t probability_offset =
                        (head * sequence + position) * sequence + key_position;
                    const float probability =
                        cache.attention_probabilities[probability_offset];
                    const std::size_t value_offset =
                        key_position * 3 * width + 2 * width + head_offset;
                    const std::size_t output_offset = position * width + head_offset;
                    float gradient = 0.0F;
                    for (std::size_t channel = 0; channel < head_width; ++channel) {
                        gradient += gradient_attention_output[output_offset + channel] *
                                    cache.qkv[value_offset + channel];
                        qkv_gradient[value_offset + channel] +=
                            probability * gradient_attention_output[output_offset + channel];
                    }
                    probability_gradient[key_position] = gradient;
                    weighted_probability_gradient += probability * gradient;
                }

                const std::size_t query_offset = position * 3 * width + head_offset;
                for (std::size_t key_position = 0; key_position <= position; ++key_position) {
                    const std::size_t probability_offset =
                        (head * sequence + position) * sequence + key_position;
                    const float probability =
                        cache.attention_probabilities[probability_offset];
                    const float score_gradient =
                        probability * (probability_gradient[key_position] -
                                       weighted_probability_gradient);
                    const std::size_t key_offset =
                        key_position * 3 * width + width + head_offset;
                    for (std::size_t channel = 0; channel < head_width; ++channel) {
                        qkv_gradient[query_offset + channel] +=
                            score_gradient * cache.qkv[key_offset + channel] * score_scale;
                        qkv_gradient[key_offset + channel] +=
                            score_gradient * cache.qkv[query_offset + channel] * score_scale;
                    }
                }
            }
        }
        std::vector<float> gradient_normalized_attention = linear_backward(
            cache.normalized_attention, sequence, width, layer.qkv_weights,
            3 * width, qkv_gradient, gradient_for(layer.qkv_weights),
            gradient_for(layer.qkv_bias));
        std::vector<float> gradient_layer_input = layer_norm_backward(
            cache.input, layer.attention_norm_scale,
            gradient_normalized_attention, sequence, width,
            gradient_for(layer.attention_norm_scale),
            gradient_for(layer.attention_norm_bias));
        for (std::size_t i = 0; i < gradient_layer_input.size(); ++i) {
            gradient_layer_input[i] += gradient_after_attention[i];
        }
        state_gradient = std::move(gradient_layer_input);
    }

    auto& token_embedding_gradient = gradient_for(model_.token_embeddings_);
    auto& position_embedding_gradient = gradient_for(model_.position_embeddings_);
    for (std::size_t position = 0; position < sequence; ++position) {
        const std::size_t token_offset =
            static_cast<std::size_t>(tokens[position]) * width;
        const std::size_t position_offset = position * width;
        for (std::size_t channel = 0; channel < width; ++channel) {
            const float gradient = state_gradient[position_offset + channel];
            token_embedding_gradient[token_offset + channel] += gradient;
            position_embedding_gradient[position_offset + channel] += gradient;
        }
    }

    double gradient_norm_squared = 0.0;
    for (const auto& tensor_gradient : gradients) {
        for (const float gradient : tensor_gradient) {
            gradient_norm_squared += static_cast<double>(gradient) * gradient;
        }
    }
    const double gradient_norm = std::sqrt(gradient_norm_squared);
    if (!std::isfinite(gradient_norm)) {
        throw std::runtime_error("gradient norm is not finite");
    }
    const float clipping_scale =
        gradient_norm > 1.0 ? static_cast<float>(1.0 / gradient_norm) : 1.0F;
    constexpr float beta1 = 0.9F;
    constexpr float beta2 = 0.999F;
    constexpr float epsilon = 1.0e-8F;
    constexpr float weight_decay = 0.01F;
    ++optimizer_step_;
    const float first_bias_correction =
        1.0F - std::pow(beta1, static_cast<float>(optimizer_step_));
    const float second_bias_correction =
        1.0F - std::pow(beta2, static_cast<float>(optimizer_step_));
    for (std::size_t tensor = 0; tensor < parameters.size(); ++tensor) {
        std::vector<float>& parameter = *parameters[tensor];
        const std::vector<float>& gradient = gradients[tensor];
        for (std::size_t i = 0; i < parameter.size(); ++i) {
            const float clipped_gradient = clipping_scale * gradient[i];
            first_moment_[tensor][i] =
                beta1 * first_moment_[tensor][i] + (1.0F - beta1) * clipped_gradient;
            second_moment_[tensor][i] =
                beta2 * second_moment_[tensor][i] +
                (1.0F - beta2) * clipped_gradient * clipped_gradient;
            const float first_estimate = first_moment_[tensor][i] / first_bias_correction;
            const float second_estimate = second_moment_[tensor][i] / second_bias_correction;
            parameter[i] *= 1.0F - learning_rate * weight_decay;
            parameter[i] -= learning_rate * first_estimate /
                            (std::sqrt(second_estimate) + epsilon);
        }
    }
    return loss;
}

}  // namespace tinyllm
