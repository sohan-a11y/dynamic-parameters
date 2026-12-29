// Reads token lists and writes the hidden state that enters every layer of the base model.
// usage: read_layers <model.gguf> <tokens.bin> <out.bin> <threads>
// tokens.bin : int32 n_seq, then for each sequence: int32 n, int32 ids[n]
// out.bin    : for each sequence: embeddings, then output of layers 0..L-2, each n x width float32
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct Grab { int n_layer; int width; std::map<int, std::vector<float>> h; };   // key 0 = embeddings, k = output of layer k-1

static int slot(const char * name) {
    if (!strcmp(name, "inp_embd") || !strcmp(name, "embd")) return 0;
    if (!strncmp(name, "l_out-", 6)) return atoi(name + 6) + 1;
    return -1;
}
static bool on_eval(ggml_tensor * t, bool ask, void * ud) {
    Grab & g = *(Grab *) ud;
    int s = slot(t->name);
    bool want = s >= 0 && s < g.n_layer && t->ne[0] == g.width && t->type == GGML_TYPE_F32;
    if (ask) return want;
    if (want) {
        size_t n = ggml_nelements(t);
        auto & v = g.h[s];
        size_t o = v.size(); v.resize(o + n);
        ggml_backend_tensor_get(t, v.data() + o, 0, n * sizeof(float));
    }
    return true;
}
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: read_layers model tokens out threads\n"); return 2; }
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "cannot load model\n"); return 1; }
    Grab g; g.n_layer = llama_model_n_layer(model); g.width = llama_model_n_embd(model);
    FILE * f = fopen(argv[2], "rb"); if (!f) return 1;
    int32_t ns = 0; if (fread(&ns, 4, 1, f) != 1) return 1;
    std::vector<std::vector<llama_token>> seqs(ns); int longest = 1;
    for (auto & s : seqs) { int32_t n; if (fread(&n, 4, 1, f) != 1 || n < 1 || n > 4096) return 1; s.resize(n); if (fread(s.data(), 4, n, f) != (size_t) n) return 1; if (n > longest) longest = n; }
    fclose(f);
    auto cp = llama_context_default_params();
    cp.n_ctx = longest + 8; cp.n_batch = longest; cp.n_ubatch = longest; cp.n_threads = cp.n_threads_batch = atoi(argv[4]);
    cp.cb_eval = on_eval; cp.cb_eval_user_data = &g;
    llama_context * ctx = llama_init_from_model(model, cp); if (!ctx) return 1;
    FILE * o = fopen(argv[3], "wb"); if (!o) return 1;
    for (auto & s : seqs) {
        g.h.clear(); llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_init(s.size(), 0, 1);
        for (size_t i = 0; i < s.size(); i++) { b.token[i] = s[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i + 1 == s.size(); }
        b.n_tokens = s.size();
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        llama_batch_free(b);
        for (int k = 0; k < g.n_layer; k++) {
            auto & v = g.h[k];
            if (v.size() != s.size() * g.width) { fprintf(stderr, "layer %d: got %zu values, expected %zu\n", k, v.size(), s.size() * g.width); return 1; }
            fwrite(v.data(), 4, v.size(), o);
        }
    }
    fclose(o); llama_free(ctx); llama_model_free(model); return 0;
}
