#include "tinyllm/model.hpp"
#include "tinyllm/compute.hpp"
#include "tinyllm/accelerator.hpp"
#include "tinyllm/dataset.hpp"
#include "tinyllm/tokenizer.hpp"
#include "tinyllm/trainer.hpp"

#include <algorithm>
#include <charconv>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

void print_usage() {
    std::cout
        << "TinyLLM - small C++ Transformer runtime\n\n"
        << "Usage:\n"
        << "  tinyllm --init-checkpoint <file>\n"
        << "  tinyllm --checkpoint <file> --prompt <text> [--tokens <count>]\n"
        << "    [--tokenizer <file>] [--mode text|code] [--language tr|en|cpp|python]\n"
        << "    [--device auto|cpu|cuda|vulkan]\n"
        << "  tinyllm --train <text-file> --output <checkpoint> [training options]\n"
        << "    --steps <count> --sequence-length <tokens> --vocab-size <count>\n"
        << "    --learning-rate <rate> --save-every <steps> --seed <integer>\n"
        << "    --mode text|code --language tr|en|cpp|python\n"
        << "    --device auto|cpu|cuda|vulkan\n"
        << "    --resume-checkpoint <file> [--tokenizer <file>]\n"
        << "  tinyllm --help\n\n"
        << "The initial checkpoint contains random, untrained weights.\n"
        << "Use only training data you are authorized to use.\n";
}

std::size_t parse_token_count(std::string_view value) {
    std::size_t result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        result > 4096) {
        throw std::invalid_argument("--tokens must be an integer from 0 to 4096");
    }
    return result;
}

template <typename Integer>
Integer parse_integer(std::string_view value, Integer minimum, Integer maximum, const char* name) {
    Integer result{};
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        result < minimum || result > maximum) {
        throw std::invalid_argument(std::string(name) + " is outside its allowed range");
    }
    return result;
}

float parse_learning_rate(std::string_view value) {
    float result = 0.0F;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        !(result > 0.0F) || result > 1.0F) {
        throw std::invalid_argument("--learning-rate must be greater than 0 and at most 1");
    }
    return result;
}

std::vector<std::uint8_t> read_corpus(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("cannot open training corpus: " + path.string());
    }
    const std::streamoff size = input.tellg();
    constexpr std::streamoff maximum_size = 512LL * 1024LL * 1024LL;
    if (size < 0 || size > maximum_size) {
        throw std::runtime_error("training corpus must be no larger than 512 MiB");
    }
    input.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> corpus(static_cast<std::size_t>(size));
    if (!corpus.empty()) {
        input.read(reinterpret_cast<char*>(corpus.data()), size);
    }
    if (!input) {
        throw std::runtime_error("failed while reading training corpus");
    }
    return corpus;
}

std::string mode_prefix(const std::string& mode, const std::string& language) {
    if (mode == "text" && (language == "tr" || language == "en")) {
        return "<|" + language + "|><|text|>";
    }
    if (mode == "code" && (language == "cpp" || language == "python")) {
        return "<|code|><|" + language + "|>";
    }
    throw std::invalid_argument(
        "use text with tr/en, or code with cpp/python");
}

std::vector<std::string> tagged_documents(
    const std::vector<std::vector<std::uint8_t>>& documents,
    const std::string& mode,
    const std::string& language) {
    const std::string prefix = mode_prefix(mode, language);
    const tinyllm::BpeTokenizer tokenizer;
    std::vector<std::string> result;
    result.reserve(documents.size());
    for (const auto& document : documents) {
        std::string text = tinyllm::decode_bytes(document);
        if (!tokenizer.contains_special_token(text)) {
            text.insert(0, prefix);
        }
        result.push_back(std::move(text));
    }
    return result;
}

std::vector<std::vector<std::uint32_t>> encode_documents(
    const std::vector<std::string>& documents,
    const tinyllm::BpeTokenizer& tokenizer) {
    std::vector<std::vector<std::uint32_t>> result;
    result.reserve(documents.size());
    for (const std::string& document : documents) {
        result.push_back(tokenizer.encode(document));
    }
    return result;
}

void train_model(
    const std::string& corpus_path,
    const std::string& output_path,
    const std::string& resume_path,
    const std::string& tokenizer_input_path,
    const std::string& tokenizer_output_path,
    std::size_t steps,
    std::size_t sequence_length,
    std::size_t save_every,
    std::size_t target_vocabulary_size,
    float base_learning_rate,
    std::uint32_t seed,
    const std::string& mode,
    const std::string& language) {
    std::vector<std::uint8_t> corpus = read_corpus(corpus_path);
    tinyllm::CorpusSplit split = tinyllm::split_documents(corpus, seed);
    const auto training_text =
        tagged_documents(split.training_documents, mode, language);
    const auto validation_text =
        tagged_documents(split.validation_documents, mode, language);

    tinyllm::BpeTokenizer tokenizer;
    if (resume_path.empty()) {
        tokenizer = tinyllm::BpeTokenizer::train(
            training_text, target_vocabulary_size);
    } else {
        const std::string tokenizer_path = tokenizer_input_path.empty()
            ? resume_path + ".tok"
            : tokenizer_input_path;
        tokenizer = tinyllm::BpeTokenizer::load(tokenizer_path);
    }

    tinyllm::Model model = [&]() {
        if (!resume_path.empty()) {
            return tinyllm::Model::load(resume_path);
        }
        tinyllm::ModelConfig config;
        config.vocab_size = tokenizer.vocabulary_size();
        config.context_size = 128;
        config.embedding_dim = 32;
        config.attention_heads = 4;
        config.layer_count = 1;
        return tinyllm::Model(config, seed);
    }();
    if (model.config().vocab_size != tokenizer.vocabulary_size()) {
        throw std::invalid_argument(
            "checkpoint and tokenizer vocabularies do not match");
    }
    if (sequence_length > model.config().context_size) {
        throw std::invalid_argument(
            "sequence length exceeds the checkpoint's model context size");
    }

    const auto training_sequences =
        encode_documents(training_text, tokenizer);
    const auto validation_sequences =
        encode_documents(validation_text, tokenizer);
    std::vector<std::vector<std::uint32_t>> validation_samples;
    const std::size_t validation_window_count =
        std::min<std::size_t>(16, validation_sequences.size());
    validation_samples.reserve(validation_window_count);
    for (std::size_t window = 0; window < validation_window_count; ++window) {
        const auto& document = validation_sequences[window];
        const std::size_t window_size =
            std::min(sequence_length + 1, document.size());
        const std::size_t start = (document.size() - window_size) / 2;
        validation_samples.emplace_back(
            document.begin() + static_cast<std::ptrdiff_t>(start),
            document.begin() + static_cast<std::ptrdiff_t>(start + window_size));
    }

    std::mt19937 random(seed);
    std::uniform_int_distribution<std::size_t> document_distribution(
        0, split.training_documents.size() - 1);
    tinyllm::Trainer trainer(model);
    const std::filesystem::path optimizer_output =
        std::filesystem::path(output_path).string() + ".adam";
    if (!resume_path.empty()) {
        const std::filesystem::path optimizer_input =
            std::filesystem::path(resume_path).string() + ".adam";
        trainer.load_optimizer_state(optimizer_input);
    }
    tokenizer.save(tokenizer_output_path);
    std::cout << "Training documents: " << split.training_documents.size()
              << ", validation documents: " << split.validation_documents.size()
              << ", exact duplicates removed: " << split.duplicate_documents_removed
              << ", vocabulary: " << tokenizer.vocabulary_size()
              << ", parameters: " << model.config().embedding_dim
              << "d / " << model.config().layer_count << " layer(s)"
              << ", compute: " << tinyllm::compute_device_description() << '\n';

    for (std::size_t step = 1; step <= steps; ++step) {
        const auto& document =
            training_sequences[document_distribution(random)];
        const std::size_t window_size =
            std::min(sequence_length + 1, document.size());
        std::uniform_int_distribution<std::size_t> start_distribution(
            0, document.size() - window_size);
        const std::size_t start = start_distribution(random);
        const std::vector<std::uint32_t> sample(
            document.begin() + static_cast<std::ptrdiff_t>(start),
            document.begin() + static_cast<std::ptrdiff_t>(start + window_size));
        const float decay = 1.0F - 0.9F * static_cast<float>(step - 1) /
                                       static_cast<float>(steps);
        const double training_loss =
            trainer.train_step(sample, base_learning_rate * decay);

        if (step % save_every == 0 || step == steps) {
            double validation_loss = 0.0;
            for (const auto& validation_sample : validation_samples) {
                validation_loss += trainer.evaluate(validation_sample);
            }
            validation_loss /= static_cast<double>(validation_samples.size());
            model.save(output_path);
            trainer.save_optimizer_state(optimizer_output);
            std::cout << "step " << step << '/' << steps
                      << " train_loss=" << training_loss
                      << " validation_loss=" << validation_loss
                      << " checkpoint=" << output_path << '\n';
        }
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        std::string checkpoint_path;
        std::string init_path;
        std::string prompt;
        std::size_t token_count = 80;
        std::string train_path;
        std::string output_path;
        std::string resume_path;
        std::string tokenizer_path;
        std::string tokenizer_output_path;
        std::string mode = "text";
        std::string language = "tr";
        std::string device = "auto";
        std::size_t training_steps = 1000;
        std::size_t sequence_length = 32;
        std::size_t save_every = 100;
        std::size_t vocabulary_size = 512;
        float learning_rate = 0.001F;
        std::uint32_t seed = 42;
        bool has_prompt = false;

        for (int i = 1; i < argc; ++i) {
            const std::string_view argument(argv[i]);
            if (argument == "--help" || argument == "-h") {
                const auto accelerators = tinyllm::accelerator_status();
                std::cout << "Accelerators:\n";
                std::cout << "  CPU/OpenMP: "
                          << (accelerators.cpu_openmp_available ? "available\n" : "unavailable\n");
                std::cout << "  Vulkan: "
                          << (accelerators.vulkan_available
                                  ? accelerators.vulkan_device + "\n"
                                  : "unavailable\n");
                std::cout << "  CUDA: "
                          << (accelerators.cuda_available
                                  ? accelerators.cuda_device + "\n"
                                  : "unavailable\n");
                print_usage();
                return 0;
            }
            if (argument == "--checkpoint" || argument == "--init-checkpoint" ||
                argument == "--prompt" || argument == "--tokens" ||
                argument == "--train" || argument == "--output" ||
                argument == "--resume-checkpoint" || argument == "--steps" ||
                argument == "--sequence-length" || argument == "--save-every" ||
                argument == "--learning-rate" || argument == "--seed" ||
                argument == "--tokenizer" || argument == "--tokenizer-output" ||
                argument == "--vocab-size" || argument == "--mode" ||
                argument == "--device" ||
                argument == "--language") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value after " + std::string(argument));
                }
                const std::string value(argv[++i]);
                if (argument == "--checkpoint") {
                    checkpoint_path = value;
                } else if (argument == "--init-checkpoint") {
                    init_path = value;
                } else if (argument == "--prompt") {
                    prompt = value;
                    has_prompt = true;
                } else if (argument == "--tokens") {
                    token_count = parse_token_count(value);
                } else if (argument == "--train") {
                    train_path = value;
                } else if (argument == "--output") {
                    output_path = value;
                } else if (argument == "--resume-checkpoint") {
                    resume_path = value;
                } else if (argument == "--tokenizer") {
                    tokenizer_path = value;
                } else if (argument == "--tokenizer-output") {
                    tokenizer_output_path = value;
                } else if (argument == "--steps") {
                    training_steps = parse_integer<std::size_t>(
                        value, 1, 1'000'000, "--steps");
                } else if (argument == "--sequence-length") {
                    sequence_length = parse_integer<std::size_t>(
                        value, 2, 4096, "--sequence-length");
                } else if (argument == "--save-every") {
                    save_every = parse_integer<std::size_t>(
                        value, 1, 1'000'000, "--save-every");
                } else if (argument == "--vocab-size") {
                    vocabulary_size = parse_integer<std::size_t>(
                        value, 264, 65536, "--vocab-size");
                } else if (argument == "--learning-rate") {
                    learning_rate = parse_learning_rate(value);
                } else if (argument == "--seed") {
                    seed = parse_integer<std::uint32_t>(
                        value, 0, std::numeric_limits<std::uint32_t>::max(), "--seed");
                } else if (argument == "--mode") {
                    mode = value;
                } else if (argument == "--device") {
                    device = value;
                } else {
                    language = value;
                }
                continue;
            }
            throw std::invalid_argument("unknown option: " + std::string(argument));
        }

        if (device == "auto") {
            tinyllm::set_compute_device(tinyllm::ComputeDevice::Automatic);
        } else if (device == "cpu") {
            tinyllm::set_compute_device(tinyllm::ComputeDevice::Cpu);
        } else if (device == "cuda") {
            tinyllm::set_compute_device(tinyllm::ComputeDevice::Cuda);
        } else if (device == "vulkan") {
            tinyllm::set_compute_device(tinyllm::ComputeDevice::Vulkan);
        } else {
            throw std::invalid_argument("--device must be auto, cpu, cuda, or vulkan");
        }

        if (!train_path.empty()) {
            if (!init_path.empty() || !checkpoint_path.empty() || has_prompt ||
                output_path.empty() || (!tokenizer_path.empty() && resume_path.empty())) {
                throw std::invalid_argument(
                    "training requires --train and --output; inference options cannot be combined");
            }
            if (tokenizer_output_path.empty()) {
                tokenizer_output_path = output_path + ".tok";
            }
            train_model(
                train_path, output_path, resume_path, tokenizer_path,
                tokenizer_output_path, training_steps, sequence_length,
                save_every, vocabulary_size, learning_rate, seed, mode, language);
            return 0;
        }

        if (!resume_path.empty() || !output_path.empty() ||
            (!tokenizer_output_path.empty() && init_path.empty())) {
            throw std::invalid_argument(
                "--resume-checkpoint and --output can only be used with --train");
        }

        if (!init_path.empty()) {
            if (!checkpoint_path.empty() || has_prompt) {
                throw std::invalid_argument(
                    "--init-checkpoint cannot be combined with inference options");
            }
            tinyllm::BpeTokenizer tokenizer;
            tinyllm::ModelConfig config;
            config.vocab_size = tokenizer.vocabulary_size();
            tinyllm::Model model(config);
            model.save(init_path);
            if (tokenizer_output_path.empty()) {
                tokenizer_output_path = init_path + ".tok";
            }
            tokenizer.save(tokenizer_output_path);
            std::cout << "Created random, untrained checkpoint: " << init_path << '\n';
            std::cout << "Created tokenizer: " << tokenizer_output_path << '\n';
            std::cout << "Train the model before expecting meaningful text.\n";
            return 0;
        }

        if (checkpoint_path.empty() || !has_prompt) {
            print_usage();
            return 2;
        }

        const std::string resolved_tokenizer_path = tokenizer_path.empty()
            ? checkpoint_path + ".tok"
            : tokenizer_path;
        const auto tokenizer = tinyllm::BpeTokenizer::load(resolved_tokenizer_path);
        const auto model = tinyllm::Model::load(checkpoint_path);
        if (model.config().vocab_size != tokenizer.vocabulary_size()) {
            throw std::invalid_argument(
                "checkpoint and tokenizer vocabularies do not match");
        }
        const auto prompt_tokens = tokenizer.encode(mode_prefix(mode, language) + prompt);
        if (prompt_tokens.empty()) {
            throw std::invalid_argument("prompt must not be empty");
        }

        const auto result = model.generate(prompt_tokens, token_count);
        std::cout << tokenizer.decode(result) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
