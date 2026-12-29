"""python3 ask.py qwen "Who was the first woman to win the Abel Prize?" "another question"      (models: qwen, kimi, granite)"""
import sys
from models import load
CUT = {"qwen": dict(k=80, mode=6, tau=.1)}      # tested for Qwen only: use the experts that carry 80% of the router's weight, add a missing one when it carries 10% of a word
L = load(sys.argv[1])
for q in sys.argv[2:]:
    r = L.ask(L.wrap(q), 80, **CUT.get(sys.argv[1], {}))
    print(f"\n{q}\n{r['text']}\n[{r['mb']} MB fetched now, {r['used'] / (len(L.exp) * L.n_exp):.1%} of the experts used, {r['total_s']:.0f} s]")
L.close()
