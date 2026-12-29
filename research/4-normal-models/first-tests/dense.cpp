// A normal (dense) LLM where each question may use only some of the feed-forward neurons. The neurons are chosen from the question itself.
// usage: dense model.gguf norms.bin threads     stdin: "W<prefix>\t<suffix>", "Q <max> <first share, 1/1000> <mode> <added per word, 1/1000> <prompt>"
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
static std::vector<std::vector<char>> on; static std::vector<float> nrm, act_, mu, um; static std::vector<double> sz, su; static long cnt = 0; static int F = 0, mode = 0, G = 0, pre = 0, suf = 0, NF = 0, NL = 0; static bool first = true, learn = false, fill = true, oracle = false;
// F: share chosen from the whole question. G: share each word may choose for itself. fill: a missing neuron keeps its average value instead of zero. oracle: choose by the true effect (cannot be known before fetching; shows the limit)
static bool cb(ggml_tensor * t, bool ask, void *) {
    bool g = !strncmp(t->name, "ffn_gate-", 9), z = !strncmp(t->name, "ffn_swiglu-", 11), up = learn && !strncmp(t->name, "ffn_up-", 7); if (ask) return (F > 0 || G > 0 || learn) && (g || z || up); if (!g && !z && !up) return true;
    int il = atoi(strchr(t->name, '-') + 1), E = t->ne[0], n = t->ne[1]; if (t->type != GGML_TYPE_F32) { fprintf(stderr, "type\n"); exit(3); } std::vector<float> v((size_t) E * n); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); size_t o0 = (size_t) il * NF;
    if (learn) { if (up) for (int r = 0; r < n; r++) for (int e = 0; e < E; e++) su[o0 + e] += fabs(v[(size_t) r * E + e]); if (z) { for (int r = 0; r < n; r++) for (int e = 0; e < E; e++) sz[o0 + e] += v[(size_t) r * E + e]; if (il == 0) cnt += n; } return true; }
    if (g) { act_.resize(v.size()); for (size_t i = 0; i < v.size(); i++) act_[i] = fabs(v[i] / (1 + expf(-v[i]))); return true; }
    const float * c = &nrm[o0], * w = &um[o0], * a0 = &mu[o0]; std::vector<int> o(E); auto & m = on[il]; if (oracle) for (int r = 0; r < n; r++) for (int e = 0; e < E; e++) act_[(size_t) r * E + e] = fabs(v[(size_t) r * E + e] - (fill ? a0[e] : 0)) * c[e]; else for (int r = 0; r < n; r++) for (int e = 0; e < E; e++) act_[(size_t) r * E + e] *= c[e] * w[e];
    if (first) std::fill(m.begin(), m.end(), 0);
    if (first && F > 0) { std::vector<float> s(E, 0); for (int r = 0; r < n; r++) { float k = r >= pre && r < n - suf ? 3 : 1; for (int e = 0; e < E; e++) { float a = act_[(size_t) r * E + e]; if (mode == 0) s[e] += k * a; else if (mode == 1) s[e] += k * a * a; else s[e] = std::max(s[e], a); } }
        for (int e = 0; e < E; e++) o[e] = e; int K = (long) E * F / 1000; std::nth_element(o.begin(), o.begin() + K - 1, o.end(), [&](int i, int j) { return s[i] > s[j]; }); for (int i = 0; i < K; i++) m[o[i]] = 1; }
    for (int r = 0; r < n; r++) {
        const float * x = &act_[(size_t) r * E]; std::vector<char> mine; if (G > 0) { for (int e = 0; e < E; e++) o[e] = e; int K = std::max(1L, (long) E * G / 1000); std::nth_element(o.begin(), o.begin() + K - 1, o.end(), [&](int i, int j) { return x[i] > x[j]; }); mine.assign(E, 0); if (F == 0 || !first || r == n - 1) for (int i = 0; i < K; i++) mine[o[i]] = 1; }
        for (int e = 0; e < E; e++) { bool k = (F > 0 && m[e]) || (!mine.empty() && mine[e]); if (!mine.empty() && mine[e]) m[e] = 1; if (!k) v[(size_t) r * E + e] = fill ? a0[e] : 0; }
    }
    ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); return true;
}
int main(int c, char ** a) {
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr); llama_backend_init(); auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; auto * m = llama_model_load_from_file(a[1], mp); if (!m) return 1; auto * vo = llama_model_get_vocab(m);
    FILE * f = fopen(a[2], "rb"); int h[2]; if (fread(h, 4, 2, f) != 2) return 1; NL = h[0]; NF = h[1]; nrm.resize((size_t) NL * NF); if (fread(nrm.data(), 4, nrm.size(), f) != nrm.size()) return 1; fclose(f); on.assign(NL, std::vector<char>(NF, 0)); mu.assign(nrm.size(), 0); um.assign(nrm.size(), 1); sz.assign(nrm.size(), 0); su = sz;
    auto cp = llama_context_default_params(); cp.n_ctx = cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = atoi(a[3]); cp.cb_eval = cb; auto * x = llama_init_from_model(m, cp); if (!x) return 1; puts("R"); fflush(stdout); std::string s;
    while (std::getline(std::cin, s)) {
        for (char & ch : s) if (ch == 1) ch = '\n';
        if (s[0] == 'W') { size_t i = s.find('\t'); std::vector<llama_token> t(4096); pre = llama_tokenize(vo, &s[1], i - 1, t.data(), 4096, false, true); suf = llama_tokenize(vo, &s[i + 1], s.size() - i - 1, t.data(), 4096, false, true); continue; }
        if (s[0] == 'L') { learn = s[1] == '1'; if (!learn) for (size_t i = 0; i < mu.size(); i++) { mu[i] = sz[i] / cnt; um[i] = su[i] / cnt; } continue; }
        char * p = &s[1]; int most = strtol(p, &p, 10); F = strtol(p, &p, 10); mode = strtol(p, &p, 10); G = strtol(p, &p, 10); fill = strtol(p, &p, 10); oracle = strtol(p, &p, 10); std::string q = p + 1, out; std::vector<llama_token> t(q.size() + 16); int n = llama_tokenize(vo, q.c_str(), q.size(), t.data(), t.size(), true, true); t.resize(n); llama_memory_clear(llama_get_memory(x), true); first = true;
        for (int k = 0; k < most; k++) { if (llama_decode(x, llama_batch_get_one(t.data(), t.size()))) break; first = false; float * g = llama_get_logits_ith(x, -1); int b = std::max_element(g, g + llama_vocab_n_tokens(vo)) - g; if (llama_vocab_is_eog(vo, b)) break; char u[256]; int w = llama_token_to_piece(vo, b, u, 256, 0, false); out.append(u, std::max(0, w)); t = {b}; }
        for (char & ch : out) if (ch == '\n') ch = ' '; long z = 0; for (auto & l : on) for (char y : l) z += y; printf("D %.4f %s\n", F || G ? (double) z / ((double) NL * NF) : 1.0, out.c_str()); fflush(stdout);
    }
}
