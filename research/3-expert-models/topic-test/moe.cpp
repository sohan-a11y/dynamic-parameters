// Keep only the experts one topic uses. usage: moe model.gguf questions.tsv answers.tsv threads
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>
const int L = 40, E = 64;
typedef std::vector<std::vector<double>> Use;                 // [layer][expert]
struct St { Use * rec = nullptr; std::vector<std::vector<char>> keep; bool mask = false; } st;
static bool cb(ggml_tensor * t, bool ask, void *) {
    const char * n = t->name; bool lo = !strncmp(n, "ffn_moe_logits-", 15), pr = !strncmp(n, "ffn_moe_probs-", 14);
    if (ask) return (lo && st.mask) || (pr && st.rec);
    if (lo && st.mask) { int il = atoi(n + 15); std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); for (size_t i = 0; i < v.size(); i++) if (!st.keep[il][i % E]) v[i] = -1e9f; ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); }
    if (pr && st.rec) { int il = atoi(n + 14); std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
        for (size_t r = 0; r + E <= v.size(); r += E) { std::vector<int> o(E); std::iota(o.begin(), o.end(), 0); std::partial_sort(o.begin(), o.begin() + 6, o.end(), [&](int a, int b) { return v[r + a] > v[r + b]; }); for (int k = 0; k < 6; k++) (*st.rec)[il][o[k]] += v[r + o[k]]; } }
    return true;
}
int main(int c, char ** a) {
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr); llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; auto * m = llama_model_load_from_file(a[1], mp); if (!m) return 1; auto * vo = llama_model_get_vocab(m);
    auto cp = llama_context_default_params(); cp.n_ctx = 512; cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = atoi(a[4]); cp.cb_eval = cb; auto * x = llama_init_from_model(m, cp); if (!x) return 1;
    struct Q { std::string topic, split, q; }; std::vector<Q> qs; std::vector<std::string> topics; std::ifstream f(a[2]); std::string s;
    while (std::getline(f, s)) { size_t i = s.find('\t'), j = s.find('\t', i + 1); qs.push_back({s.substr(0, i), s.substr(i + 1, j - i - 1), s.substr(j + 1)}); if (std::find(topics.begin(), topics.end(), qs.back().topic) == topics.end()) topics.push_back(qs.back().topic); }
    auto run = [&](const std::string & q) {
        std::string p = "<|start_of_role|>user<|end_of_role|>" + q + " Answer in a few words.<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>", out; std::vector<llama_token> t(256); int n = llama_tokenize(vo, p.c_str(), p.size(), t.data(), 256, false, true); t.resize(n);
        llama_memory_clear(llama_get_memory(x), true);
        for (int k = 0; k < 24; k++) { if (llama_decode(x, llama_batch_get_one(t.data(), t.size()))) return std::string("ERROR"); float * g = llama_get_logits_ith(x, -1); int b = std::max_element(g, g + llama_vocab_n_tokens(vo)) - g; if (llama_vocab_is_eog(vo, b)) break; char buf[64]; int w = llama_token_to_piece(vo, b, buf, 64, 0, false); out.append(buf, std::max(0, w)); t = {b}; }
        for (char & ch : out) if (ch == '\n' || ch == '\t') ch = ' '; return out; };
    std::map<std::string, Use> use; FILE * o = fopen(a[3], "w"); auto put = [&](const std::string & cfg, const Q & q) { fprintf(o, "%s\t%s\t%s\t%s\n", cfg.c_str(), q.topic.c_str(), q.q.c_str(), run(q.q).c_str()); fflush(o); };
    for (auto & q : qs) if (q.split == "learn") { if (!use.count(q.topic)) use[q.topic] = Use(L, std::vector<double>(E, 0)); st.rec = &use[q.topic]; run(q.q); } st.rec = nullptr;
    auto top = [&](const Use & u, int K) { std::vector<std::vector<char>> k(L, std::vector<char>(E, 0)); for (int l = 0; l < L; l++) { std::vector<int> r(E); std::iota(r.begin(), r.end(), 0); std::sort(r.begin(), r.end(), [&](int i, int j) { return u[l][i] > u[l][j]; }); for (int i = 0; i < K; i++) k[l][r[i]] = 1; } return k; };
    printf("experts used at all, share of 64, by topic:"); for (auto & t : topics) { int n = 0; for (auto & l : use[t]) for (double v : l) n += v > 0; printf(" %s %.0f%%", t.c_str(), 100.0 * n / (L * E)); } puts("");
    for (int K : {32, 16, 8}) { printf("top %d shared between topics:", K); for (size_t i = 0; i < topics.size(); i++) for (size_t j = i + 1; j < topics.size(); j++) { auto A = top(use[topics[i]], K), B = top(use[topics[j]], K); int n = 0; for (int l = 0; l < L; l++) for (int e = 0; e < E; e++) n += A[l][e] && B[l][e]; printf(" %.0f%%", 100.0 * n / (L * K)); } puts(""); } fflush(stdout);
    for (auto & q : qs) if (q.split == "test") put("all", q);
    st.mask = true; std::mt19937 rng(7);
    for (int K : {32, 16, 8, 6}) for (std::string mode : {"own", "other", "random"}) {
        if (mode != "own" && (K == 32 || K == 6)) { if (K == 6) continue; }
        for (size_t i = 0; i < topics.size(); i++) {
            if (mode == "random") { Use u(L, std::vector<double>(E)); for (auto & l : u) for (double & v : l) v = rng(); st.keep = top(u, K); } else st.keep = top(use[topics[(i + (mode == "other" ? topics.size() / 2 : 0)) % topics.size()]], K);
            for (auto & q : qs) if (q.split == "test" && q.topic == topics[i]) put(mode + std::to_string(K), q);
        }
        printf("done %s %d\n", mode.c_str(), K); fflush(stdout);
    }
    return 0;
}
