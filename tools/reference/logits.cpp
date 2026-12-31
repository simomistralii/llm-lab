// Writes llama.cpp's logits for a list of tokens, as raw f32, to compare with `llm-lab logits`.
// usage: ref-logits model.gguf 1,2,3 one|all [mapped] > out.f32
// one: a token at a time, all: as one batch. mapped: use the weights where the file is mapped, without a rearranged copy.
// Says on stderr how long the tokens took, without loading.
#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    std::vector<llama_token> ids;
    std::stringstream ss(argv[2]);
    for (std::string p; std::getline(ss, p, ',');) ids.push_back(std::stoi(p));
    const bool one = !strcmp(argv[3], "one");
    llama_backend_init();
    auto mp = llama_model_default_params();
    if (argc > 4 && !strcmp(argv[4], "mapped")) mp.use_extra_bufts = false;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "cannot load\n"); return 1; }
    auto cp = llama_context_default_params();
    cp.n_ctx = ids.size() + 8;
    cp.n_batch = cp.n_ubatch = ids.size() + 8;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    llama_context * c = llama_init_from_model(m, cp);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    const int64_t t0 = llama_time_us();
    std::vector<double> passes;
    llama_batch b = llama_batch_init(ids.size(), 0, 1);
    for (size_t i = 0; i < ids.size();) {
        b.n_tokens = 0;
        const size_t end = one ? i + 1 : ids.size();
        for (; i < end; i++) {
            const int k = b.n_tokens++;
            b.token[k] = ids[i]; b.pos[k] = i; b.n_seq_id[k] = 1; b.seq_id[k][0] = 0; b.logits[k] = 1;
        }
        const int64_t start = llama_time_us();
        if (llama_decode(c, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        passes.push_back((llama_time_us() - start) / 1e3);
        for (int k = 0; k < b.n_tokens; k++) fwrite(llama_get_logits_ith(c, k), sizeof(float), nv, stdout);
    }
    const double took = (llama_time_us() - t0) / 1e3;
    std::sort(passes.begin(), passes.end());
    const size_t n = passes.size();
    fprintf(stderr, "%zu tokens in %.0f ms; a pass took %.1f ms in the middle, %.1f ms at 95%%, %.1f ms at most\n", ids.size(), took, passes[n / 2], passes[n * 95 / 100], passes[n - 1]);
    return 0;
}
