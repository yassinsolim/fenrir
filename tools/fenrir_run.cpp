// fenrir-run: command-line text generation.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "cli.hpp"
#include "common/log.hpp"
#include "engine/chat.hpp"
#include "engine/transformer.hpp"

using namespace fenrir;

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: fenrir-run -m model.gguf -p \"prompt\" [options]\n\n"
                 "%s"
                 "  -p, --prompt TEXT      prompt text\n"
                 "  -f, --file PATH        read the prompt from a file\n"
                 "  -n, --n-predict N      tokens to generate (default: 128)\n"
                 "  --chat                 wrap the prompt in the model's chat template\n"
                 "  --system TEXT          system message for --chat\n"
                 "  --temp T               temperature; 0 = greedy (default: 0.8)\n"
                 "  --top-k N              top-k filter, 0 = off (default: 40)\n"
                 "  --top-p P              nucleus filter, 1 = off (default: 0.95)\n"
                 "  --seed N               sampling seed (default: random)\n"
                 "  --ignore-eos           keep generating past end-of-generation tokens\n",
                 tools::kCommonUsage);
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        tools::CommonArgs common;
        std::string prompt;
        std::string system;
        bool chat = false;
        GenerationParams gen;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (tools::parse_common(argc, argv, i, common)) continue;
            if (arg == "-p" || arg == "--prompt") {
                prompt = tools::next_value(argc, argv, i);
            } else if (arg == "-f" || arg == "--file") {
                prompt = read_file(tools::next_value(argc, argv, i));
            } else if (arg == "-n" || arg == "--n-predict") {
                gen.max_tokens = tools::to_int(tools::next_value(argc, argv, i), "-n");
            } else if (arg == "--chat") {
                chat = true;
            } else if (arg == "--system") {
                system = tools::next_value(argc, argv, i);
            } else if (arg == "--temp") {
                gen.sampling.temperature = tools::to_float(tools::next_value(argc, argv, i), "--temp");
            } else if (arg == "--top-k") {
                gen.sampling.top_k = tools::to_int(tools::next_value(argc, argv, i), "--top-k");
            } else if (arg == "--top-p") {
                gen.sampling.top_p = tools::to_float(tools::next_value(argc, argv, i), "--top-p");
            } else if (arg == "--seed") {
                gen.sampling.seed = std::stoull(tools::next_value(argc, argv, i));
            } else if (arg == "--ignore-eos") {
                gen.ignore_eos = true;
            } else if (arg == "-h" || arg == "--help") {
                usage();
                return 0;
            } else {
                throw std::invalid_argument("unknown option " + arg);
            }
        }
        if (common.model.empty() || prompt.empty()) {
            usage();
            return 1;
        }
        log::set_verbose(common.verbose);

        TransformerOptions options;
        options.model_path = common.model;
        options.backend = common.backend;
        options.backend_options = tools::backend_options(common);
        const auto tr = Transformer::load(options);
        log::info("model: %s", tr->model().summary().c_str());
        log::info("backend: %s, loaded in %.2f s", tr->backend().description().c_str(), tr->load_seconds());

        std::string text = prompt;
        if (chat) {
            const ChatTemplate tmpl = ChatTemplate::detect(tr->model());
            std::vector<ChatMessage> messages;
            if (!system.empty()) messages.push_back({"system", system});
            messages.push_back({"user", prompt});
            text = tmpl.render(messages);
            log::debug("chat template: %s", tmpl.name());
        }
        const std::vector<int32_t> tokens = tr->tokenizer().encode(text, tr->tokenizer().add_bos(), true);

        const GenerationStats st = tr->generate(tokens, gen, [](std::string_view piece) {
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            return true;
        });
        std::fputc('\n', stdout);
        std::fflush(stdout);

        const double gbps = st.decode_tps() * static_cast<double>(tr->backend().decode_bytes()) / 1e9;
        log::info("prompt: %d tokens in %.3f s (%.1f tok/s)", st.n_prompt - st.n_cached, st.prefill_seconds,
                  st.prefill_tps());
        log::info("decode: %d tokens in %.3f s (%.2f tok/s, %.1f GB/s effective weight bandwidth), finish: %s",
                  st.n_decode, st.decode_seconds, st.decode_tps(), gbps, st.finish_reason.c_str());
        return 0;
    } catch (const std::exception& e) {
        log::error("%s", e.what());
        return 1;
    }
}
