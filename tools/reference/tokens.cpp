// Writes llama.cpp's tokens for texts that are separated by zero bytes, a line for each.
// usage: ref-tokens model.gguf < texts
#include "llama.h"
#include <cstdio>
#include <iterator>
#include <iostream>
#include <string>
#include <vector>

int main(int, char ** argv) {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    const llama_vocab * v = llama_model_get_vocab(m);
    std::string all((std::istreambuf_iterator<char>(std::cin)), {});
    for (size_t at = 0; at <= all.size();) {
        size_t end = all.find('\0', at);
        if (end == std::string::npos) end = all.size();
        std::vector<llama_token> t(end - at + 8);
        const int n = llama_tokenize(v, all.data() + at, end - at, t.data(), t.size(), false, false);
        for (int i = 0; i < n; i++) printf("%d ", t[i]);
        printf("\n");
        at = end + 1;
    }
}
