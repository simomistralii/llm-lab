// Writes what the layer of a model that guesses ahead (MTP) says after each token, given what llama.cpp's model thought of the token
// before it, as raw f32, to compare with `llm-lab logits --ahead --gpu`.
// usage: ref-ahead model.gguf 1,2,3 > out.f32
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    std::vector<llama_token> ids;
    std::stringstream ss(argv[2]);
    for (std::string p; std::getline(ss, p, ',');) ids.push_back(std::stoi(p));
    const int n = ids.size();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.load_mtp = true;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "cannot load\n"); return 1; }
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = n + 8;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    llama_context * c = llama_init_from_model(m, cp);
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = c;
    llama_context * d = llama_init_from_model(m, cp);
    if (!c || !d) { fprintf(stderr, "no context\n"); return 1; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m)), wide = llama_model_n_embd_nextn(m);
    llama_set_embeddings_nextn(c, true, false);
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) { b.token[i] = ids[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
    b.n_tokens = n;
    if (llama_decode(c, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    std::vector<float> h((size_t) n * wide, 0.0f);
    memcpy(h.data() + wide, llama_get_embeddings_nextn(c), (size_t) (n - 1) * wide * sizeof(float));
    b.embd = h.data();
    if (llama_decode(d, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(d, i), sizeof(float), nv, stdout);
    b.embd = nullptr;
    return 0;
}
