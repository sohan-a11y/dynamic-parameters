// Runs a mixture-of-experts model whose expert parameters are NOT in the file yet.
// Before a layer uses its experts, it prints which ones the router chose and waits until they have been written into the file.
// usage: engine model.gguf threads ctx fetch|full     stdin: "Q <max> <prompt, line breaks as \x01>" / "ok"     stdout: "F layer e e e", "T piece", "D tokens seconds_waiting seconds"
#include "llama.h"
#include "ggml-backend.h"
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <vector>
// the file is mostly holes: never let the engine read it all in advance
extern "C" void * mmap(void * a, size_t n, int p, int f, int fd, off_t o) { return (void *) syscall(SYS_mmap, a, n, p, f & ~MAP_POPULATE, fd, o); }
extern "C" int posix_madvise(void *, size_t, int) { return 0; }
extern "C" int madvise(void *, size_t, int) { return 0; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<std::set<int>> have(512); static bool fetch = true; static double waited = 0; static long picks = 0;
// choosing from the question itself: at most K experts per layer (0 = no limit); a missing one is added later only when it carries at least `tau` of a word's weight
static int K = 0, mode = 0, used = 6; static float tau = 9; static std::vector<std::set<int>> allow(512), seen(512); static bool first = true; static int pre = 0, suf = 0;
static bool sig = false; static std::vector<float> prob;      // some routers (DeepSeek, Kimi) use a sigmoid and add a correction before choosing: rank by the corrected score, weigh by the plain one
static void choose(ggml_tensor * t, int il) {
    int E = t->ne[0], n = t->ne[1]; std::vector<float> v((size_t) E * n); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
    auto wt = [&](int row, int e, float m) { return sig ? (double) prob[(size_t) row * E + e] : exp(v[(size_t) row * E + e] - m); };
    std::vector<double> sc(E, 0); std::vector<int> o(E); std::vector<std::pair<float,int>> late;
    for (int r = 0; r < n; r++) {
        float * x = &v[(size_t) r * E], m = *std::max_element(x, x + E); for (int i = 0; i < E; i++) o[i] = i; std::partial_sort(o.begin(), o.begin() + used, o.end(), [&](int i, int j) { return x[i] > x[j]; });
        double z = 0; for (int k = 0; k < used; k++) z += wt(r, o[k], m);
        for (int k = 0; k < used; k++) { double q = wt(r, o[k], m) / z; if (first) { if (mode == 0) sc[o[k]] += q; else if (mode == 1) sc[o[k]] = std::max(sc[o[k]], q); else if (mode == 2) sc[o[k]] += q * q; else if (mode == 3 || mode == 5) sc[o[k]] += q; else sc[o[k]] += q * (r >= pre && r < n - suf ? 3 : 1); } else if (q >= tau && !allow[il].count(o[k])) allow[il].insert(o[k]); }
    }
    if (first) { for (int i = 0; i < E; i++) o[i] = i; std::sort(o.begin(), o.end(), [&](int i, int j) { return sc[i] > sc[j]; }); allow[il].clear(); double all = 0, sum = 0; for (double q : sc) all += q; for (int k = 0; k < E && sc[o[k]] > 0; k++) { if (k >= used && (mode >= 5 ? sum >= all * K / 100.0 : k >= K)) break; allow[il].insert(o[k]); sum += sc[o[k]]; } for (int k = 0; (int) allow[il].size() < used; k++) allow[il].insert(o[k]); }      // modes 5 and 6: K is the share of the router's weight to cover, in percent
    for (size_t i = 0; i < v.size(); i++) if (!allow[il].count(i % E)) v[i] = -1e9f; ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
}
// a big lookup table (Qwen's per-word memory): the words themselves say which rows are needed, so only those rows are fetched
static std::set<int> rows_here; static long rows_read = 0; static bool broken = false;
static void table(ggml_tensor * t) {
    ggml_tensor * i = t->src[1]; std::vector<int32_t> r(ggml_nelements(i)); ggml_backend_tensor_get(i, r.data(), 0, r.size() * 4); std::set<int> need; for (int x : r) { rows_read++; if (!rows_here.count(x)) need.insert(x); } if (need.empty() || !fetch) return;
    printf("B"); for (int x : need) { printf(" %d", x); rows_here.insert(x); } puts(""); fflush(stdout); double t0 = now(); std::string s; if (!std::getline(std::cin, s) || s != "ok") broken = true; waited += now() - t0; }
static bool cb(ggml_tensor * t, bool ask, void *) {
    if (ask && t->op == GGML_OP_GET_ROWS && !strncmp(t->src[0]->name, "per_layer_token_embd", 20)) table(t);
    bool w = !strncmp(t->name, "ffn_moe_topk-", 13), lo = sig ? !strncmp(t->name, "ffn_moe_probs_biased-", 21) : !strncmp(t->name, "ffn_moe_logits-", 15), pr = sig && !strncmp(t->name, "ffn_moe_probs-", 14); if (ask) return w || ((lo || pr) && K > 0);
    if (pr && K > 0) { prob.resize(ggml_nelements(t)); ggml_backend_tensor_get(t, prob.data(), 0, prob.size() * 4); return true; }
    if (lo && K > 0) { choose(t, atoi(strrchr(t->name, '-') + 1)); return true; }
    if (!w) return true;
    int il = atoi(t->name + 13), k = t->ne[0], n = t->ne[1]; std::set<int> need; std::vector<int32_t> row(k);
    for (int r = 0; r < n; r++) { ggml_backend_tensor_get(t, row.data(), r * t->nb[1], k * 4); for (int e : row) { picks++; seen[il].insert(e); if (!have[il].count(e)) need.insert(e); } }
    if (need.empty() || !fetch) return true;
    printf("F %d", il); for (int e : need) { printf(" %d", e); have[il].insert(e); } puts(""); fflush(stdout);
    double t0 = now(); std::string s; if (!std::getline(std::cin, s) || s != "ok") return false; waited += now() - t0; return true;
}
int main(int c, char ** a) {
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr); llama_backend_init(); fetch = !strcmp(a[4], "fetch");
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.use_extra_bufts = false; mp.check_tensors = false; auto * m = llama_model_load_from_file(a[1], mp); if (!m) return 1; auto * vo = llama_model_get_vocab(m); { char b[32]; for (const char * k : {"general.architecture"}) { char ar[64]; llama_model_meta_val_str(m, k, ar, 64); if (llama_model_meta_val_str(m, (std::string(ar) + ".expert_used_count").c_str(), b, 32) > 0) used = atoi(b); if (llama_model_meta_val_str(m, (std::string(ar) + ".expert_gating_func").c_str(), b, 32) > 0) sig = atoi(b) == 2; fprintf(stderr, "router: %s, %d experts per word\n", sig ? "sigmoid" : "softmax", used); } }
    auto cp = llama_context_default_params(); cp.n_ctx = cp.n_batch = cp.n_ubatch = atoi(a[3]); cp.n_threads = cp.n_threads_batch = atoi(a[2]); cp.cb_eval = cb; auto * x = llama_init_from_model(m, cp); if (!x) return 1;
    puts("R"); fflush(stdout); std::string s;
    while (std::getline(std::cin, s)) {
        if (s[0] == 'H') { int il, e; char * p = &s[1]; il = strtol(p, &p, 10); while (*p) { e = strtol(p, &p, 10); have[il].insert(e); while (*p == ' ') p++; } continue; }      // already on disk
        if (s[0] == 'E') { int il, e; char * p = &s[1]; il = strtol(p, &p, 10); while (*p) { e = strtol(p, &p, 10); have[il].erase(e); while (*p == ' ') p++; } continue; }      // removed from disk
        if (s[0] == 'W') { for (char & ch : s) if (ch == 1) ch = '\n'; size_t i = s.find('\t'); std::vector<llama_token> t(4096); pre = llama_tokenize(vo, &s[1], i - 1, t.data(), 4096, false, true); suf = llama_tokenize(vo, &s[i + 1], s.size() - i - 1, t.data(), 4096, false, true); continue; }
        if (s[0] != 'Q') continue; char * p = &s[1]; int most = strtol(p, &p, 10); K = strtol(p, &p, 10); mode = strtol(p, &p, 10); tau = strtof(p, &p); first = true; for (auto & u : seen) u.clear(); std::string q = p + 1; for (char & ch : q) if (ch == 1) ch = '\n';
        std::vector<llama_token> t(q.size() + 16); int n = llama_tokenize(vo, q.c_str(), q.size(), t.data(), t.size(), false, true); t.resize(n); llama_memory_clear(llama_get_memory(x), true); waited = 0; double t0 = now(); int made = 0;
        for (; made < most; made++) {
            if (llama_decode(x, llama_batch_get_one(t.data(), t.size()))) { puts("X"); break; }
            first = false; float * g = llama_get_logits_ith(x, -1); int b = std::max_element(g, g + llama_vocab_n_tokens(vo)) - g; if (llama_vocab_is_eog(vo, b)) break;
            char u[256]; int w = llama_token_to_piece(vo, b, u, 256, 0, false); std::string o(u, std::max(0, w)); for (char & ch : o) if (ch == '\n') ch = 1; printf("T %s\n", o.c_str()); fflush(stdout); t = {b};
        }
        int uq = 0; for (size_t l = 0; l < seen.size(); l++) if (!seen[l].empty()) { uq += seen[l].size(); printf("U %zu", l); for (int e : seen[l]) printf(" %d", e); puts(""); } printf("D %d %d %.2f %.2f %d\n", n, made, waited, now() - t0, uq); fflush(stdout);
    }
}
