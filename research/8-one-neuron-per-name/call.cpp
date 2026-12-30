// The small model on an ordinary processor, with neurons that are called by a name.
// Plain llama.cpp, nothing in it is changed: the called row is added to the stream after layer L while the last word of the name is read, then switched off again.
// When the small model itself writes the name in its answer, the name calls its row again.
// build:  g++ -O2 -std=c++17 call.cpp -I $L/include -I $L/ggml/include -L $L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o call
// run:    call model.gguf L threads     (requests on standard input, answers on standard output; see ask.py)
// request: "<pieces> <most new words>\n", then for each piece "<bytes> <0|1>\n" + the text, and, where the flag is 1, the row (n_embd x float32) that is added at the last word of that piece
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
using namespace std; typedef vector<llama_token> Toks;
static Toks words(const llama_vocab * v, const string & t) { int n = -llama_tokenize(v, t.data(), t.size(), nullptr, 0, false, true); Toks o(max(n, 0)); if (n > 0) llama_tokenize(v, t.data(), t.size(), o.data(), n, false, true); return o; }
int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "call model.gguf layer threads\n"); return 1; }
    const int L = atoi(argv[2]), th = atoi(argv[3]); llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr); ggml_backend_load_all();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) return 2;
    auto cp = llama_context_default_params(); cp.n_ctx = 4096; cp.n_batch = 512; cp.n_threads = cp.n_threads_batch = th; llama_context * c = llama_init_from_model(m, cp); if (!c) return 3;
    const llama_vocab * v = llama_model_get_vocab(m); const int d = llama_model_n_embd(m), nl = llama_model_n_layer(m), nv = llama_vocab_n_tokens(v); llama_batch b = llama_batch_init(512, 0, 1); vector<float> cv((size_t) d * nl);
    printf("ready %d %d\n", d, nl); fflush(stdout); int np, most;
    while (cin >> np >> most) {
        auto t0 = chrono::steady_clock::now(); llama_memory_clear(llama_get_memory(c), true); int pos = 0, calls = 0; bool ok = true;
        auto feed = [&](const llama_token * t, int n, bool last) { for (int a = 0; a < n && ok; a += 512) { b.n_tokens = min(512, n - a); for (int i = 0; i < b.n_tokens; i++) { b.token[i] = t[a + i]; b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = last && a + i == n - 1; } pos += b.n_tokens; ok = llama_decode(c, b) == 0; } };
        Toks wait; vector<pair<string, vector<float>>> have; const size_t at = (size_t) d * (L - 2);
        auto called = [&](const vector<float> & r, const llama_token * t, bool last) { copy(r.begin(), r.end(), cv.begin() + at); llama_set_adapter_cvec(c, cv.data(), cv.size(), d, L - 1, L - 1); feed(t, 1, last); llama_set_adapter_cvec(c, nullptr, 0, 0, 0, 0); calls++; };      // layer L-1, counted from 0, is the L-th layer
        for (int p = 0; p < np; p++) {
            long len; int flag; cin >> len >> flag; cin.get(); string t(len, 0); cin.read(&t[0], len); Toks w = words(v, t); wait.insert(wait.end(), w.begin(), w.end());
            if (flag) {
                vector<float> r(d); cin.read((char *) r.data(), d * 4); llama_token z = wait.back(); wait.pop_back(); if (!wait.empty()) feed(wait.data(), wait.size(), false); wait.clear(); called(r, &z, p == np - 1); have.push_back({t.substr(t[0] == ' '), r});
            }
        }
        if (!wait.empty()) feed(wait.data(), wait.size(), true);
        auto t1 = chrono::steady_clock::now(); string out; int n = 0;
        while (ok && n < most) {
            const float * g = llama_get_logits_ith(c, -1); int k = 0; for (int i = 1; i < nv; i++) if (g[i] > g[k]) k = i;
            if (llama_vocab_is_eog(v, k)) break; char s[256]; int q = llama_token_to_piece(v, k, s, sizeof s, 0, false); if (q > 0) out.append(s, q); n++; if (n == most) break;
            const vector<float> * r = nullptr; for (auto & h : have) if (out.size() >= h.first.size() && out.compare(out.size() - h.first.size(), string::npos, h.first) == 0) r = &h.second;
            if (r) called(*r, &k, true); else feed(&k, 1, true);
        }
        auto t2 = chrono::steady_clock::now(); auto ms = [](auto a, auto z) { return (long) chrono::duration_cast<chrono::milliseconds>(z - a).count(); };
        printf("%zu %d %d %ld %ld\n", out.size(), calls, n, ms(t0, t1), ms(t1, t2)); fwrite(out.data(), 1, out.size(), stdout); printf("\n"); fflush(stdout); if (!ok) fprintf(stderr, "decode failed\n");
    }
}
