// A small model writes, a big model checks. The big model is never here as a whole: its layers pass through memory in groups, like the cars of a train.
// All waiting questions ride on the same pass. The result is what the big model would have written alone (greedy).
// usage: train small.gguf big.gguf threads ctx_big max_words_per_pass seqs
// stdin : "L 7 15 23 ..." last layer of each group | "A id most small_prompt \t big_prompt" | "RUN draft branches branch_len tau fill looks" (looks: after so many passes the small model finishes alone, 0 = no limit) | "ok"
// stdout: "W id id" word rows needed | "G g" group needed, waits for ok | "X g" group no longer needed | "P ..." one pass done | "T id made passes text" | "S id text" first draft | "END"
#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <map>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <vector>
extern "C" void * mmap(void * a, size_t n, int p, int f, int fd, off_t o) { return (void *) syscall(SYS_mmap, a, n, p, f & ~MAP_POPULATE, fd, o); }
extern "C" int posix_madvise(void *, size_t, int) { return 0; }
extern "C" int madvise(void *, size_t, int) { return 0; }
// the big model is loaded without its weights: room is reserved, but no memory is used until a group arrives
static bool hollow = false; typedef void (*set_fn)(ggml_tensor *, const void *, size_t, size_t);
extern "C" void ggml_backend_tensor_set(ggml_tensor * t, const void * d, size_t o, size_t n) { static set_fn f = (set_fn) dlsym(RTLD_NEXT, "ggml_backend_tensor_set"); if (hollow && ggml_n_dims(t) > 1) return; f(t, d, o, n); }
extern "C" void __libc_free(void *); static void * bigp[64]; static size_t bign[64]; static int nbig = 0;
extern "C" void free(void * p) { for (int i = 0; i < nbig; i++) if (bigp[i] == p && p) { syscall(SYS_munmap, p, bign[i]); bigp[i] = nullptr; return; } __libc_free(p); }
extern "C" int posix_memalign(void ** p, size_t al, size_t n) { if (n > (size_t) 1 << 29) { void * q = (void *) syscall(SYS_mmap, nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); if (q == MAP_FAILED) return 12; *p = q; bigp[nbig] = q; bign[nbig++] = n; return 0; } *p = aligned_alloc(al, (n + al - 1) / al * al); return *p ? 0 : 12; }
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);
struct Part { ggml_tensor * t; size_t at; bool ffn = false; int down = -1; }; static std::vector<std::vector<Part>> lay; static std::vector<Part> tail_; static Part rowsT{nullptr, 0}; static char * raw = nullptr; static size_t rawn = 0; static double packing = 0;
static void forget(ggml_tensor * t) { uintptr_t a = ((uintptr_t) t->data + 4095) / 4096 * 4096, e = ((uintptr_t) t->data + ggml_backend_buffer_get_alloc_size(t->buffer, t)) / 4096 * 4096; if (e > a) syscall(SYS_madvise, a, e - a, MADV_DONTNEED); }
typedef std::vector<llama_token> Toks;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<int> last; static double waited = 0;                        // last[g] = last layer of group g; the group after these is the output head
template <class F> static void each_part(int g, F f) { if (g == (int) last.size()) { for (auto & p : tail_) f(p); return; } for (int l = g ? last[g - 1] + 1 : 0; l <= last[g]; l++) for (auto & p : lay[l]) f(p); }
static int once = 0; static bool changed_only = false; static std::string marks; static std::vector<float> score; static std::vector<std::vector<float>> dn; static std::vector<int> whose, whose_out; static int FF = 0, NL = 0;
static void weigh(int g) {                                                       // the size of each neuron's output list
    if (marks.empty() || g >= (int) last.size()) return; for (int l = g ? last[g - 1] + 1 : 0; l <= last[g]; l++) for (auto & p : lay[l]) if (p.down >= 0) { int n = p.t->ne[0], m = p.t->ne[1]; size_t z = ggml_row_size(p.t->type, n); auto f = ggml_get_type_traits(p.t->type)->to_float; std::vector<float> q(n), & d = dn[l]; d.assign(n, 0); for (int i = 0; i < m; i += 4) { f(raw + p.at + i * z, q.data(), n); for (int j = 0; j < n; j++) d[j] += q[j] * q[j]; } } }
static void mark(ggml_tensor * t) {
    int l = atoi(t->name + 13), n = t->ne[0], m = t->ne[1]; auto & w = m == (int) whose.size() ? whose : whose_out; if (m != (int) w.size() || dn[l].empty()) return; std::vector<float> e(n);
    for (int i = 0; i < m; i++) { if (w[i] < 0) continue; const float * z = (const float *) ((char *) t->data + i * t->nb[1]); double s = 1e-30; for (int j = 0; j < n; j++) s += e[j] = z[j] * z[j] * dn[l][j]; float * o = &score[((size_t) w[i] * NL + l) * FF]; for (int j = 0; j < n; j++) o[j] += e[j] / s; } }
static int stay = 0; static std::set<int> home;                 // with memory to spare, the first `stay` groups are kept and never fetched again
static bool need(int g) {
        if (home.count(g)) return true;
    double t = now(); printf("G %d\n", g); fflush(stdout); std::string s; if (!std::getline(std::cin, s) || s != "ok") return false; waited += now() - t; t = now();
    weigh(g); each_part(g, [](Part & p) { if (!changed_only || p.ffn) ggml_backend_tensor_set(p.t, raw + p.at, 0, ggml_nbytes(p.t)); }); packing += now() - t; if (marks.empty()) { printf("X %d\n", g); fflush(stdout); } return true;      // unpacked into the fast layout; the raw bytes can go
}
static void done(int g) { if (!marks.empty()) { printf("X %d\n", g); fflush(stdout); } if (g < stay) { home.insert(g); return; } each_part(g, [](Part & p) { forget(p.t); }); printf("Z %d\n", g); fflush(stdout); }
static bool cb(ggml_tensor * t, bool ask, void *) {
    if (!marks.empty() && !strncmp(t->name, "ffn_gate_par-", 13)) { if (!ask) mark(t); return true; }
    if (strncmp(t->name, "l_out-", 6)) return !ask; int il = atoi(t->name + 6); size_t g = std::find(last.begin(), last.end(), il) - last.begin(); if (g == last.size()) return !ask; if (ask) return true;
    done(g); return need(g + 1);
}
static llama_model * load(const char * f, bool far) { auto p = llama_model_default_params(); p.n_gpu_layers = 0; p.check_tensors = false; if (far) p.load_mode = LLAMA_LOAD_MODE_NONE; hollow = far; auto * m = llama_model_load_from_file(f, p); hollow = false; if (!far || !m) return m;
    ggml_context * gc = nullptr; gguf_init_params gp{true, &gc}; auto * G = gguf_init_from_file(f, gp); size_t base = gguf_get_data_offset(G); int fd = open(f, O_RDONLY); struct stat st; fstat(fd, &st); rawn = st.st_size; raw = (char *) syscall(SYS_mmap, nullptr, rawn, PROT_READ, MAP_SHARED, fd, 0); NL = llama_model_n_layer(m); lay.resize(NL); dn.resize(NL);
    bool tied = gguf_find_tensor(G, "output.weight") < 0;
    for (auto & x : llama_internal_get_tensor_map(m)) { auto i = gguf_find_tensor(G, x.first.c_str()); if (i < 0 || ggml_n_dims(x.second) < 2) continue; Part p{x.second, base + gguf_get_tensor_offset(G, i), x.first.find(".ffn_") != std::string::npos}; if (x.first.find("ffn_down.weight") != std::string::npos) { p.down = 1; FF = x.second->ne[0]; } int l; if (sscanf(x.first.c_str(), "blk.%d.", &l) == 1) lay[l].push_back(p); else if (x.first == "output.weight") tail_.push_back(p); else if (x.first == "token_embd.weight" && !tied) rowsT = p; else { ggml_backend_tensor_set(p.t, raw + p.at, 0, ggml_nbytes(p.t)); continue; } forget(p.t); }
    return m; }
static Toks tok(const llama_vocab * v, const std::string & s) { Toks t(s.size() + 16); t.resize(llama_tokenize(v, s.c_str(), s.size(), t.data(), t.size(), false, true)); return t; }
static std::string text(const llama_vocab * v, const Toks & t) { std::string o; char u[256]; for (auto x : t) { int w = llama_token_to_piece(v, x, u, 256, 0, false); o.append(u, std::max(0, w)); } for (char & c : o) if (c == '\n') c = 1; return o; }
struct Path { int from; Toks t; };                                             // from: how many words of the main draft come before this branch
struct Req { int id, most, small_at = 0, big_at = 0, passes = 0, got = 0; Toks ps, pb, a; std::vector<Path> p; std::vector<float> conf; std::vector<llama_token> second; bool first = true, end = false; };
static void add(llama_batch & b, llama_token t, llama_pos p, const std::vector<llama_seq_id> & s, bool out) { int i = b.n_tokens++; b.token[i] = t; b.pos[i] = p; b.n_seq_id[i] = s.size(); for (size_t k = 0; k < s.size(); k++) b.seq_id[i][k] = s[k]; b.logits[i] = out; }
int main(int, char ** a) {
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr); llama_backend_init();
    int th = atoi(a[3]), cb_ = atoi(a[4]), W = atoi(a[5]), SQ = atoi(a[6]); bool solo = !strcmp(a[1], "-"); auto * mb = load(a[2], true), * ms = solo ? mb : load(a[1], false); if (!ms || !mb) return 1; auto * vs = llama_model_get_vocab(ms), * vb = llama_model_get_vocab(mb); int NV = llama_vocab_n_tokens(vs), NB = llama_vocab_n_tokens(vb);
    auto c = llama_context_default_params(); c.n_threads = c.n_threads_batch = th; c.kv_unified = true; c.n_seq_max = SQ; c.n_ctx = cb_; c.n_batch = 4096; c.n_ubatch = 512; auto * xs = solo ? nullptr : llama_init_from_model(ms, c);
    c.n_batch = c.n_ubatch = W; c.cb_eval = cb; auto * xb = llama_init_from_model(mb, c); if ((!xs && !solo) || !xb) return 1; auto * Kb = llama_get_memory(xb), * Ks = solo ? Kb : llama_get_memory(xs);
    std::vector<std::pair<int, std::string>> carry; puts("R"); fflush(stdout); std::vector<Req> Q; std::string s; std::set<llama_token> rows; llama_batch B = llama_batch_init(W, 0, SQ), b = llama_batch_init(4096, 0, 1);
    while (std::getline(std::cin, s)) {
        for (char & ch : s) if (ch == 1) ch = '\n';
        if (s[0] == 'L') { last.clear(); char * p = &s[1]; while (*p) { last.push_back(strtol(p, &p, 10)); while (*p == ' ') p++; } continue; }
        if (s[0] == 'K') { stay = atoi(&s[1]); continue; }
        if (s[0] == 'N') { marks = s.size() > 2 ? s.substr(2) : ""; once = !marks.empty(); continue; }          // one pass only, and score every neuron
        if (s[0] == 'H') { home.clear(); home.insert(last.size()); changed_only = true; continue; }                // new neurons are coming; attention and the word tables stay
        if (s[0] == 'C') { char pa[300]; int n = 0; sscanf(&s[2], "%299s%n", pa, &n); auto & q = Q.back(); char * p = &s[2 + n]; while (*p) { while (*p == ' ') p++; if (*p) q.a.push_back(strtol(p, &p, 10)); } carry.push_back({(int) Q.size() - 1, pa}); continue; }   // go on from words that are already checked, with the notes of the full pass
        if (s[0] == 'A') { char * p = &s[1]; Req r; r.id = strtol(p, &p, 10); r.most = strtol(p, &p, 10); std::string x = p + 1; size_t i = x.find('\t'); r.ps = tok(vs, x.substr(0, i)); r.pb = tok(vb, x.substr(i + 1)); Q.push_back(r); continue; }
        if (s[0] != 'R') continue; int D = 0, BR = 0, BL = 0; float tau = 1; int fill = 320, looks = 0; sscanf(s.c_str(), "RUN %d %d %d %f %d %d", &D, &BR, &BL, &tau, &fill, &looks); if (!solo) llama_memory_clear(Ks, true); llama_memory_clear(Kb, true); if (solo) D = 0; int R = Q.size(), S = BR + 1; if (R * S > SQ) { puts("too many"); return 1; }
        for (auto & c : carry) { size_t k = 0; llama_token z[4]; if (!llama_state_seq_load_file(xb, c.second.c_str(), c.first * S, z, 4, &k)) { puts("no notes"); return 1; } Q[c.first].big_at = Q[c.first].pb.size() + Q[c.first].a.size() - 1; } carry.clear(); if (!marks.empty()) score.assign((size_t) R * 2 * NL * FF, 0);
        for (int pass = 1;; pass++) {
            std::vector<int> act; for (int r = 0; r < R; r++) if (!Q[r].end) act.push_back(r); if (act.empty()) break; bool alone = looks && pass > looks && !solo; { std::stable_sort(act.begin(), act.end(), [&](int i, int j) { return (Q[i].big_at > 0) > (Q[j].big_at > 0); }); int left = W, wish = std::min(D, 24) + BR * BL + 2; std::vector<int> in; for (int r : act) { int n = (Q[r].big_at ? 1 : Q[r].pb.size() + Q[r].a.size()) + wish; if (n > left && !in.empty()) continue; left -= n; in.push_back(r); } act = in; } double t0 = now(); waited = packing = 0;
            // 1. the small model writes ahead, all questions together
            for (int r : act) { auto & q = Q[r]; q.p.assign(1, Path{0, {}}); q.conf.clear(); q.second.clear(); if (!solo) llama_memory_seq_rm(Ks, r * S, q.small_at, -1); }
            if (D > 0) {
                std::vector<Toks> todo(R); for (int r : act) { auto & q = Q[r]; Toks all = q.ps; all.insert(all.end(), q.a.begin(), q.a.end()); q.small_at = std::min<int>(q.small_at, all.size() - 1); llama_memory_seq_rm(Ks, r * S, q.small_at, -1); todo[r].assign(all.begin() + q.small_at, all.end()); }
                std::vector<int> live = act, pos(R); for (int r : act) pos[r] = Q[r].small_at; int room = W; for (int r : act) room -= (Q[r].big_at ? 1 : Q[r].pb.size() + Q[r].a.size()) + 2; int each = std::max(1, room / (int) act.size()); each = std::min(D, BR ? std::max(1, each - BR * BL) : each); std::vector<int> lim(R); for (int r : act) lim[r] = alone ? Q[r].most : Q[r].first ? D : std::min(each, std::max(std::max(12, fill / (int) act.size()), 2 * Q[r].got));      // write further ahead for questions where the last guess went well
                while (!live.empty()) {
                    b.n_tokens = 0; std::vector<int> at(R, -1); for (int r : live) for (size_t i = 0; i < todo[r].size(); i++) { bool e = i + 1 == todo[r].size(); if (e) at[r] = b.n_tokens; add(b, todo[r][i], pos[r]++, {r * S}, e); }
                    if (llama_decode(xs, b)) { puts("small failed"); return 1; }
                    std::vector<int> nx; for (int r : live) {
                        auto & q = Q[r]; float * g = llama_get_logits_ith(xs, at[r]); int b1 = 0, b2 = 1; if (g[1] > g[0]) std::swap(b1, b2); for (int i = 2; i < NV; i++) if (g[i] > g[b1]) { b2 = b1; b1 = i; } else if (g[i] > g[b2]) b2 = i;
                        double z = 0; for (int i = 0; i < NV; i++) z += exp(g[i] - g[b1]); q.conf.push_back(1 / z); q.second.push_back(b2); q.p[0].t.push_back(b1); todo[r] = {b1};
                        if (!llama_vocab_is_eog(vs, b1) && (int) q.p[0].t.size() < (q.first ? each : lim[r]) && (int) (q.a.size() + q.p[0].t.size()) < q.most) nx.push_back(r);
                    } live = nx;
                }
                for (int r : act) { auto & q = Q[r]; q.small_at = q.ps.size() + q.a.size(); if (q.first) { q.first = false; printf("S %d %s\n", q.id, text(vs, q.p[0].t).c_str()); } }
                if (alone) { for (int r : act) { auto & q = Q[r]; for (auto x : q.p[0].t) { if (llama_vocab_is_eog(vs, x) || (int) q.a.size() >= q.most) break; q.a.push_back(x); } q.end = true; llama_memory_seq_rm(Kb, r * S, -1, -1); llama_memory_seq_rm(Ks, r * S, -1, -1); printf("T %d %zu %d %s\n", q.id, q.a.size(), q.passes, text(vb, q.a).c_str()); } fflush(stdout); continue; }
                // 2. where it was least sure, it also writes a second version
                if (BR) { std::vector<std::pair<int,int>> bl; std::vector<int> bp; std::vector<Toks> cur;
                    for (int r : act) { auto & q = Q[r]; std::vector<int> o(q.conf.size()); for (size_t i = 0; i < o.size(); i++) o[i] = i; std::sort(o.begin(), o.end(), [&](int i, int j) { return q.conf[i] < q.conf[j]; });
                        for (int k = 0; k < BR && k < (int) o.size() && q.conf[o[k]] < .97f; k++) { Path x{o[k], {q.second[o[k]]}}; int sq = r * S + q.p.size(); llama_memory_seq_rm(Ks, sq, -1, -1); llama_memory_seq_cp(Ks, r * S, sq, 0, q.small_at + o[k]); bl.push_back({r, (int) q.p.size()}); bp.push_back(q.small_at + o[k]); q.p.push_back(x); } }
                    std::vector<int> L; for (size_t i = 0; i < bl.size(); i++) if (!llama_vocab_is_eog(vs, Q[bl[i].first].p[bl[i].second].t[0])) L.push_back(i);
                    for (int st = 1; st < BL && !L.empty(); st++) { b.n_tokens = 0; for (int i : L) add(b, Q[bl[i].first].p[bl[i].second].t.back(), bp[i]++, {bl[i].first * S + bl[i].second}, true); if (llama_decode(xs, b)) { puts("small failed"); return 1; }
                        std::vector<int> nx; int k = 0; for (int i : L) { float * g = llama_get_logits_ith(xs, k++); int t = std::max_element(g, g + NV) - g; Q[bl[i].first].p[bl[i].second].t.push_back(t); if (!llama_vocab_is_eog(vs, t)) nx.push_back(i); } L = nx; }
                    for (auto & x : bl) llama_memory_seq_rm(Ks, x.first * S + x.second, -1, -1); }
            }
            double t1 = now();
            // 3. everything goes through the big model in one pass
            B.n_tokens = 0; std::vector<std::vector<std::vector<int>>> at(R); std::vector<int> nw(R);
            for (int r : act) {
                auto & q = Q[r]; int np = q.p.size(); std::vector<llama_seq_id> every; for (int k = 0; k < np; k++) every.push_back(r * S + k); for (int k = 1; k < np; k++) { llama_memory_seq_rm(Kb, r * S + k, -1, -1); llama_memory_seq_cp(Kb, r * S, r * S + k, 0, -1); }
                Toks all = q.pb; all.insert(all.end(), q.a.begin(), q.a.end()); for (int i = q.big_at; i < (int) all.size(); i++) add(B, all[i], i, every, i + 1 == (int) all.size()); int root = B.n_tokens - 1, P = all.size(); at[r].resize(np); at[r][0].push_back(root);
                auto & m = q.p[0].t; for (int i = 0; i < (int) m.size() && !llama_vocab_is_eog(vb, m[i]); i++) { std::vector<llama_seq_id> w{(llama_seq_id) (r * S)}; for (int k = 1; k < np; k++) if (q.p[k].from > i) w.push_back(r * S + k); at[r][0].push_back(B.n_tokens); add(B, m[i], P + i, w, true); }
                for (int k = 1; k < np; k++) { at[r][k].push_back(at[r][0][std::min<int>(q.p[k].from, at[r][0].size() - 1)]); for (int i = 0; i < (int) q.p[k].t.size() && !llama_vocab_is_eog(vb, q.p[k].t[i]) && B.n_tokens < W; i++) { at[r][k].push_back(B.n_tokens); add(B, q.p[k].t[i], P + q.p[k].from + i, {r * S + k}, true); } }
                nw[r] = P;
            }
            std::string w; for (int i = 0; i < B.n_tokens; i++) if (rows.insert(B.token[i]).second) w += " " + std::to_string(B.token[i]); if (!w.empty()) { printf("W%s\n", w.c_str()); fflush(stdout); std::string k; if (!std::getline(std::cin, k) || k != "ok") return 1; if (rowsT.t) { size_t z = rowsT.t->nb[1]; std::string q = w; char * p = &q[0]; while (*p) { size_t id = strtol(p, &p, 10); while (*p == ' ') p++; ggml_backend_tensor_set(rowsT.t, raw + rowsT.at + id * z, id * z, z); } } }
            if (!marks.empty()) { whose.assign(B.n_tokens, -1); whose_out.clear(); std::vector<int> owner(B.n_tokens, -1); for (int r : act) for (size_t i = 1; i < at[r][0].size(); i++) owner[at[r][0][i]] = r; for (int i = 0; i < B.n_tokens; i++) { int r = B.seq_id[i][0] / S; if (B.pos[i] > 0) whose[i] = r * 2 + (owner[i] >= 0); if (B.logits[i]) whose_out.push_back(whose[i]); } }
            if (!need(0)) return 1; int e = llama_decode(xb, B); if (e) { printf("big failed %d\n", e); return 1; } done(last.size());
            // 4. keep the longest version that the big model agrees with, plus its own next word
            int got = 0; auto pick = [&](int i) { float * g = llama_get_logits_ith(xb, i); return (llama_token) (std::max_element(g, g + NB) - g); };
            auto fine = [&](int i, llama_token x) { float * g = llama_get_logits_ith(xb, i); return x < NB && (tau < 1 ? g[x] >= *std::max_element(g, g + NB) + log(tau) : pick(i) == x); };      // tau < 1: a word is fine when the big model finds it at least tau times as likely as its own favourite
            for (int r : act) {
                auto & q = Q[r]; Toks best; int bk = 0; q.passes++;
                for (size_t k = 0; k < q.p.size(); k++) { Toks t; bool ok = true; if (k) for (int i = 0; i < q.p[k].from && ok; i++) { ok = fine(at[r][0][i], q.p[0].t[i]); if (ok) t.push_back(q.p[0].t[i]); } if (!ok) continue;
                    for (size_t i = 0; i < at[r][k].size(); i++) { if (i < q.p[k].t.size() && fine(at[r][k][i], q.p[k].t[i])) { t.push_back(q.p[k].t[i]); continue; } t.push_back(pick(at[r][k][i])); break; }
                    if (t.size() > best.size()) { best = t; bk = k; } }
                for (size_t i = 0; i < best.size(); i++) if (llama_vocab_is_eog(vb, best[i]) || (int) (q.a.size() + i) >= q.most) { best.resize(i); q.end = true; break; }
                q.a.insert(q.a.end(), best.begin(), best.end()); got += best.size(); q.got = best.size(); if ((int) q.a.size() >= q.most) q.end = true;
                if (bk) { llama_memory_seq_rm(Kb, r * S, -1, -1); llama_memory_seq_cp(Kb, r * S + bk, r * S, 0, -1); } for (size_t k = 1; k < q.p.size(); k++) llama_memory_seq_rm(Kb, r * S + k, -1, -1);
                q.big_at = q.pb.size() + q.a.size() - 1; llama_memory_seq_rm(Kb, r * S, q.big_at, -1); if (q.end) { llama_memory_seq_rm(Kb, r * S, -1, -1); if (!solo) llama_memory_seq_rm(Ks, r * S, -1, -1); printf("T %d %zu %d %s\n", q.id, q.a.size(), q.passes, text(vb, q.a).c_str()); }
            }
            if (once) for (int r : act) { auto & q = Q[r]; std::string pa = marks + ".notes" + std::to_string(q.id); llama_token z = 0; if (!q.end) llama_state_seq_save_file(xb, pa.c_str(), r * S, &z, 1); printf("U %d %d", q.id, (int) q.end); for (auto x : q.a) printf(" %d", x); puts(""); if (!q.end) printf("T %d %zu %d %s\n", q.id, q.a.size(), q.passes, text(vb, q.a).c_str()); q.end = true; }
            printf("P %d questions %zu checked %d kept %d write %.1f check %.1f wait %.1f unpack %.1f\n", pass, act.size(), B.n_tokens, got, t1 - t0, now() - t1, waited, packing); fflush(stdout);
        }
        if (!marks.empty()) { FILE * f = fopen(marks.c_str(), "wb"); fwrite(score.data(), 4, score.size(), f); fclose(f); } Q.clear(); puts("END"); fflush(stdout);
    }
    fflush(stdout); _exit(0);
}
