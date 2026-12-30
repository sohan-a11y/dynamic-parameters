"""Questions about names (PopQA): the question, where the name stands in it, and all accepted answers."""
import csv, json, os, random, time, urllib.request as u
P = "/home/claude/recall/popqa.tsv"
def fetch(url, k=0):
    try: return u.urlopen(url, timeout=60).read()
    except Exception:
        if k > 12: raise
        time.sleep(35); return fetch(url, k + 1)          # Hugging Face limits calls per minute: wait, then ask again
if not os.path.exists(P): b = fetch("https://huggingface.co/datasets/akariasai/PopQA/resolve/main/test.tsv"); open(P, "wb").write(b)
PRE = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
POST = " Reply with only the answer, nothing else.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
def load(seed=0, pre=PRE, post=POST):
    R = list(csv.DictReader(open(P, encoding="utf8"), delimiter="\t")); out = []; seen = set()
    for r in R:
        q, sub = r["question"], r["subj"]; a = q.rfind(sub)
        if a < 0 or (sub, r["prop"]) in seen: continue
        seen.add((sub, r["prop"])); out.append(dict(q=q, sub=sub, prop=r["prop"], obj=r["obj"], ans=json.loads(r["possible_answers"]), pop=int(float(r["s_pop"] or 0)), a=a, pre=pre, post=post))
    random.Random(seed).shuffle(out); return out
def ids(net, it):
    """token ids of the whole prompt, and the positions of the name's words"""
    left = it["pre"] + it["q"][:it["a"]]; name = it["sub"]; right = it["q"][it["a"] + len(name):] + it["post"]
    if left.endswith(" "): left, name = left[:-1], " " + name          # words carry their space
    A, B, C = net.enc(left), net.enc(name), net.enc(right); return A + B + C, list(range(len(A), len(A) + len(B)))
