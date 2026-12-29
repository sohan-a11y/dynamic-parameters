# Test data

| File | What it holds |
|---|---|
| `questions.json` | 39 hard questions with the strings that count as right |
| `answers.json` | The short answers of 40 open models and of the fixed 4B model |
| `live24.json` | 24 new questions run live through the site: every vote, the outcome, and what changed after three bugs were fixed |
| `score.py` | Replays the answers through the site's own agreement rule (`app/agree.py`) |

**How the answers were recorded.** Each model got the question followed by "Reply with only the name, place, year or word. If you do not know, reply: unknown". Temperature 0, at most 20 to 24 tokens, thinking switched off where the model allows it. gpt-oss 20b always thinks, so it got 200 tokens; four of its answers were still empty, and its score is probably too low. All files are 4-bit GGUF, run with llama.cpp on 2 CPU cores.

**Known weak points.** One person chose the questions, with a lean towards India and science. An answer counts as right if it contains one of the accepted strings. The six-model team and the rule were chosen on the 39 questions. The 24 live questions were not used for that, but three bugs were found on them, which is why both runs are listed.
