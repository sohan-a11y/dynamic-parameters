// Shows pictures, video or sound to a multimodal model and writes the hidden state that enters every layer.
// usage: read_media <model.gguf> <mmproj.gguf> <out.bin> <threads> <max image tokens> <prompt with <__media__> marks> <file>...
// out.bin: int32 n_tokens, then embeddings and the output of layers 0..L-2, each n x width float32
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
struct Grab { int n_layer, width; bool first = false; std::map<int, std::vector<float>> h; };
static bool on_eval(ggml_tensor * t, bool ask, void * ud) {
    Grab & g = *(Grab *) ud; const char * n = t->name; int s = -1; bool over = false;
    // sound and pictures enter as a plain input, which is never "computed": read it as the source of the first layer's norm
    if (!strcmp(n, "norm-0") && t->src[0] && t->src[0]->type == GGML_TYPE_F32 && t->src[0]->ne[0] == g.width) {
        if (ask) return !g.first;
        if (!g.first) {
            ggml_tensor * x = t->src[0]; auto & v = g.h[0]; size_t rows = x->ne[1], o = v.size(); v.resize(o + rows * g.width);
            for (size_t r = 0; r < rows; r++) ggml_backend_tensor_get(x, v.data() + o + r * g.width, r * x->nb[1], g.width * 4);
            g.first = true;
        }
        return true;
    }
    if (!strncmp(n, "l_out-1", 8)) { if (!ask) g.first = false; }
    if (!strncmp(n, "l_out-", 6)) s = atoi(n + 6) + 1;
    else if (!strncmp(n, "deepstack_out-", 14)) { s = atoi(n + 14) + 1; over = true; }
    bool want = s >= 0 && s < g.n_layer && t->type == GGML_TYPE_F32 && t->ne[0] % g.width == 0;
    if (ask) return want;
    if (want) {
        size_t full = t->ne[0], rows = t->ne[1]; std::vector<float> all(full * rows); ggml_backend_tensor_get(t, all.data(), 0, all.size() * 4);
        auto & v = g.h[s]; if (over) v.resize(v.size() - rows * g.width);
        size_t o = v.size(); v.resize(o + rows * g.width);
        for (size_t r = 0; r < rows; r++) memcpy(v.data() + o + r * g.width, all.data() + r * full, g.width * 4);
    }
    return true;
}
int main(int argc, char ** argv) {
    if (argc < 7) { fprintf(stderr, "usage: read_media model mmproj out threads max_tokens prompt files...\n"); return 2; }
    auto quiet = [](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); };
    llama_log_set(quiet, nullptr); mtmd_helper_log_set(quiet, nullptr); llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp); if (!model) return 1;
    auto pp = mtmd_context_params_default(); pp.use_gpu = false; pp.n_threads = atoi(argv[4]); pp.warmup = false; if (atoi(argv[5]) > 0) pp.image_max_tokens = atoi(argv[5]);
    mtmd_context * mc = mtmd_init_from_file(argv[2], model, pp); if (!mc) return 1;
    std::vector<mtmd_bitmap *> bm;
    for (int i = 7; i < argc; i++) { auto w = mtmd_helper_bitmap_init_from_file(mc, argv[i], false, mtmd_helper_init_opt_default()); if (!w.bitmap) { fprintf(stderr, "cannot read %s\n", argv[i]); return 1; } bm.push_back(w.bitmap); }
    mtmd_input_text tx{argv[6], strlen(argv[6]), false, true}; mtmd_input_chunks * ch = mtmd_input_chunks_init();
    if (mtmd_tokenize(mc, ch, &tx, (const mtmd_bitmap **) bm.data(), bm.size())) { fprintf(stderr, "tokenize failed\n"); return 1; }
    int n = mtmd_helper_get_n_tokens(ch);
    Grab g{llama_model_n_layer(model), llama_model_n_embd(model), {}};
    auto cp = llama_context_default_params(); cp.n_ctx = n + 64; cp.n_batch = cp.n_ubatch = n + 8; cp.n_threads = cp.n_threads_batch = atoi(argv[4]); cp.cb_eval = on_eval; cp.cb_eval_user_data = &g;
    llama_context * ctx = llama_init_from_model(model, cp); if (!ctx) return 1;
    llama_pos past = 0; if (mtmd_helper_eval_chunks(mc, ctx, ch, 0, 0, n + 8, true, &past)) { fprintf(stderr, "eval failed\n"); return 1; }
    FILE * o = fopen(argv[3], "wb"); int32_t nn = n; fwrite(&nn, 4, 1, o);
    for (int k = 0; k < g.n_layer; k++) { auto & v = g.h[k]; if (v.size() != (size_t) n * g.width) { fprintf(stderr, "layer %d: got %zu, expected %zu\n", k, v.size(), (size_t) n * g.width); return 1; } fwrite(v.data(), 4, v.size(), o); }
    fclose(o); printf("%d tokens, %d layers, width %d\n", n, g.n_layer, g.width); return 0;
}
