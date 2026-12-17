#include "tinyllm/model.hpp"
#include "tinyllm/compute.hpp"
#include "tinyllm/accelerator.hpp"
#include "tinyllm/dataset.hpp"
#include "tinyllm/tokenizer.hpp"
#include "tinyllm/trainer.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_byte_tokenizer_round_trip() {
    const std::string text = "Merhaba, dünya!";
    require(tinyllm::decode_bytes(tinyllm::encode_bytes(text)) == text,
            "byte tokenizer must preserve UTF-8 input bytes");
}

void test_forward_and_checkpoint_round_trip() {
    tinyllm::ModelConfig config;
    config.context_size = 16;
    config.embedding_dim = 16;
    config.attention_heads = 4;
    config.layer_count = 1;
    const tinyllm::Model model(config, 123);
    const std::vector<std::uint32_t> tokens{72, 101, 108, 108, 111};
    const auto before = model.forward(tokens);
    require(before.size() == config.vocab_size, "forward must return one logit per token");
    for (const float value : before) {
        require(std::isfinite(value), "forward logits must be finite");
    }

    const auto path = std::filesystem::temp_directory_path() / "tinyllm-test-checkpoint.bin";
    model.save(path);
    const auto restored = tinyllm::Model::load(path);
    const auto after = restored.forward(tokens);
    std::filesystem::remove(path);
    require(before == after, "checkpoint round trip must preserve model outputs");
}

void test_generation_and_input_validation() {
    tinyllm::ModelConfig config;
    config.context_size = 8;
    config.embedding_dim = 8;
    config.attention_heads = 2;
    config.layer_count = 1;
    const tinyllm::Model model(config, 5);
    const std::vector<std::uint32_t> prompt{72, 105};
    const auto first = model.generate(prompt, 3, 0.0F, 1, 7);
    const auto second = model.generate(prompt, 3, 0.0F, 1, 7);
    require(first.size() == prompt.size() + 3, "generation must append requested token count");
    require(first == second, "greedy generation must be deterministic");
    const auto no_new_tokens = model.generate(prompt, 0);
    require(no_new_tokens == prompt, "zero-token generation must preserve the prompt");

    bool rejected = false;
    try {
        (void)model.forward({config.vocab_size});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "forward must reject tokens outside the vocabulary");
}

void test_training_updates_model() {
    tinyllm::ModelConfig config;
    config.context_size = 8;
    config.embedding_dim = 8;
    config.attention_heads = 2;
    config.layer_count = 1;
    tinyllm::Model model(config, 17);
    tinyllm::Trainer trainer(model);
    const std::vector<std::uint32_t> sample(9, static_cast<std::uint32_t>('a'));
    const double initial_loss = trainer.evaluate(sample);
    for (int step = 0; step < 30; ++step) {
        trainer.train_step(sample, 0.03F);
    }
    const double final_loss = trainer.evaluate(sample);
    require(final_loss < initial_loss, "training steps must reduce loss on a repeated sample");
}

void test_bpe_round_trip_and_special_tokens() {
    const tinyllm::BpeTokenizer tokenizer = tinyllm::BpeTokenizer::train(
        {"abababababab", "abababababab", "c++ python python"}, 300);
    const std::string text = "<|tr|><|text|>Merhaba dünya! <|code|><|python|>print('hi')";
    const auto encoded = tokenizer.encode(text);
    require(tokenizer.decode(encoded) == text, "BPE must round-trip UTF-8 and special tokens");
    require(tokenizer.vocabulary_size() > 264, "repeated byte pairs must produce BPE merges");
    require(encoded[0] == tokenizer.special_token_id("<|tr|>"),
            "language markers must receive reserved token IDs");

    const auto path =
        std::filesystem::temp_directory_path() / "tinyllm-test-tokenizer.bin";
    tokenizer.save(path);
    const auto restored = tinyllm::BpeTokenizer::load(path);
    std::filesystem::remove(path);
    require(restored.encode(text) == encoded, "saved tokenizer must preserve token IDs");
}

void test_document_split_deduplicates_without_leakage() {
    const auto corpus = tinyllm::encode_bytes(
        "first document\r\n\r\nsecond document\r\n\r\nthird document\r\n\r\nfirst document");
    const auto split = tinyllm::split_documents(corpus, 11);
    const auto repeated_split = tinyllm::split_documents(corpus, 11);
    require(split.duplicate_documents_removed == 1, "exact duplicate paragraphs must be removed");
    require(split.training_documents.size() == 2, "two documents must remain in training");
    require(split.validation_documents.size() == 1, "one document must be held out");
    require(split.training_documents == repeated_split.training_documents &&
                split.validation_documents == repeated_split.validation_documents,
            "document split must be deterministic for a fixed seed");
    for (const auto& training_document : split.training_documents) {
        for (const auto& validation_document : split.validation_documents) {
            require(training_document != validation_document,
                    "a document must not appear in both data splits");
        }
    }
}

void test_cuda_dense_kernels_when_available() {
    if (!tinyllm::cuda_available()) {
        return;
    }

    const std::vector<float> input{1.0F, 2.0F, 3.0F, 4.0F};
    const std::vector<float> weights{0.5F, -1.0F, 2.0F, 1.0F};
    const std::vector<float> bias{0.1F, -0.2F};
    const std::vector<float> output_gradient{1.0F, 2.0F, -1.0F, 0.5F};

    tinyllm::set_compute_device(tinyllm::ComputeDevice::Cpu);
    std::vector<float> expected_output(4, 0.0F);
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t output = 0; output < 2; ++output) {
            expected_output[row * 2 + output] =
                input[row * 2] * weights[output * 2] +
                input[row * 2 + 1] * weights[output * 2 + 1] + bias[output];
        }
    }
    std::vector<float> expected_input_gradient(4, 0.0F);
    std::vector<float> expected_weight_gradient(4, 0.0F);
    std::vector<float> expected_bias_gradient(2, 0.0F);
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t output = 0; output < 2; ++output) {
            for (std::size_t channel = 0; channel < 2; ++channel) {
                expected_input_gradient[row * 2 + channel] +=
                    output_gradient[row * 2 + output] * weights[output * 2 + channel];
                expected_weight_gradient[output * 2 + channel] +=
                    output_gradient[row * 2 + output] * input[row * 2 + channel];
            }
            expected_bias_gradient[output] += output_gradient[row * 2 + output];
        }
    }

    tinyllm::set_compute_device(tinyllm::ComputeDevice::Cuda);
    std::vector<float> output;
    require(tinyllm::try_linear_forward(
                input, 2, 2, weights, bias, 2, output),
            "forced CUDA forward must execute on the GPU");
    for (std::size_t i = 0; i < output.size(); ++i) {
        require(std::abs(output[i] - expected_output[i]) < 1.0e-5F,
                "CUDA forward must match CPU output");
    }

    std::vector<float> weight_gradient(4, 0.0F);
    std::vector<float> bias_gradient(2, 0.0F);
    std::vector<float> input_gradient;
    require(tinyllm::try_linear_backward(
                input, 2, 2, weights, 2, output_gradient,
                weight_gradient, bias_gradient, input_gradient),
            "forced CUDA backward must execute on the GPU");
    for (std::size_t i = 0; i < input_gradient.size(); ++i) {
        require(std::abs(input_gradient[i] - expected_input_gradient[i]) < 1.0e-5F,
                "CUDA input gradients must match CPU");
    }
    for (std::size_t i = 0; i < weight_gradient.size(); ++i) {
        require(std::abs(weight_gradient[i] - expected_weight_gradient[i]) < 1.0e-5F,
                "CUDA weight gradients must match CPU");
    }
    for (std::size_t i = 0; i < bias_gradient.size(); ++i) {
        require(std::abs(bias_gradient[i] - expected_bias_gradient[i]) < 1.0e-5F,
                "CUDA bias gradients must match CPU");
    }
    tinyllm::set_compute_device(tinyllm::ComputeDevice::Automatic);
}

void test_vulkan_dense_forward_when_available() {
    if (!tinyllm::accelerator_status().vulkan_available) {
        return;
    }

    const std::vector<float> input{1.0F, 2.0F, 3.0F, 4.0F};
    const std::vector<float> weights{0.5F, -1.0F, 2.0F, 1.0F};
    const std::vector<float> bias{0.1F, -0.2F};
    tinyllm::set_compute_device(tinyllm::ComputeDevice::Vulkan);
    std::vector<float> output;
    require(tinyllm::try_linear_forward(
                input, 2, 2, weights, bias, 2, output),
            "Vulkan dense forward must execute");
    require(std::abs(output[0] - (-1.4F)) < 1.0e-5F,
            "Vulkan forward must match the CPU calculation");
    require(std::abs(output[1] - 3.8F) < 1.0e-5F,
            "Vulkan forward must match the CPU calculation");
    tinyllm::set_compute_device(tinyllm::ComputeDevice::Automatic);
}

void test_adamw_state_round_trip() {
    tinyllm::ModelConfig config;
    config.context_size = 8;
    config.embedding_dim = 8;
    config.attention_heads = 2;
    config.layer_count = 1;
    tinyllm::Model first(config, 21);
    tinyllm::Trainer first_trainer(first);
    const std::vector<std::uint32_t> sample(9, static_cast<std::uint32_t>('a'));
    first_trainer.train_step(sample, 0.01F);
    first_trainer.train_step(sample, 0.01F);

    const auto model_path =
        std::filesystem::temp_directory_path() / "tinyllm-test-adam-model.bin";
    const auto state_path =
        std::filesystem::temp_directory_path() / "tinyllm-test-adam.bin";
    first.save(model_path);
    first_trainer.save_optimizer_state(state_path);

    tinyllm::Model resumed = tinyllm::Model::load(model_path);
    tinyllm::Trainer resumed_trainer(resumed);
    resumed_trainer.load_optimizer_state(state_path);

    tinyllm::Model expected = tinyllm::Model::load(model_path);
    tinyllm::Trainer expected_trainer(expected);
    expected_trainer.load_optimizer_state(state_path);
    const double resumed_loss = resumed_trainer.train_step(sample, 0.01F);
    const double expected_loss = expected_trainer.train_step(sample, 0.01F);
    require(resumed_loss == expected_loss,
            "two loaded AdamW states must produce identical next-step losses");

    std::filesystem::remove(model_path);
    std::filesystem::remove(state_path);
}

}  // namespace

int main() {
    try {
        test_byte_tokenizer_round_trip();
        test_forward_and_checkpoint_round_trip();
        test_generation_and_input_validation();
        test_training_updates_model();
        test_bpe_round_trip_and_special_tokens();
        test_document_split_deduplicates_without_leakage();
        test_cuda_dense_kernels_when_available();
        test_vulkan_dense_forward_when_available();
        test_adamw_state_round_trip();
        std::cout << "All TinyLLM tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failure: " << error.what() << '\n';
        return 1;
    }
}
