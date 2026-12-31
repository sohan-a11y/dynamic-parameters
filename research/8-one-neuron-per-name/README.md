# One neuron per name: a normal giant model, read once, then called by name

**The question.** A normal model has no separate parts: every neuron takes part in every word. So how can a small computer *call* only what it needs from a normal model with 70 or 253 billion parameters, when that model doesn't even fit on its disk?

**What worked.** Don't call the giant's own neurons. Read the giant once, piece by piece, straight from Hugging Face, and press what it says about each name into **one new neuron** for a small model. Later, a name in a question calls its neuron over the internet. That is one row of 3,072 numbers, 3 KB. The giant is never stored and doesn't run again.

    giant on Hugging Face ──► a few pieces in memory ──► used for all questions at once ──► dropped ──► next pieces     once
    what it said about a name ──► pressed into one row of 3,072 numbers ──► the bank, on the internet                   once per name
    "Who wrote the screenplay of Kes?" ──► the name calls its row ──► the frozen small model answers                     every question

Both models stay frozen. Only the new rows are made. The small model is Llama 3.2 3B.

## Results

Questions in wordings that were never used to make a neuron. The two numbers are two different new wordings.

| Giant (a normal model) | Questions | Small model alone | With called neurons | The giant itself |
|---|---|---|---|---|
| Llama 3.3, **70 B** | 300 random facts | 73, 74 | **149, 148** | 146 |
| | 24 facts from our earlier tests | 10, 10 | **20, 20** | 20 |
| Nemotron Ultra, **253 B** | 200 random facts | 55, 53 | **77, 82** | 78 |
| | 90 facts, three in one neuron | 35, 34 | **44, 45** | 40 |
| | 50 places whose country the small model doesn't know | 1, 5 | **14, 15** | 15 |
| | 50 Python functions whose module the small model doesn't know | 1, 3 | **26, 26** | 29 |
| | 24 facts from our earlier tests | 10, 10 | **18, 19** | 19 |

- With its neurons, the 3 B model reaches the level of the giant on these questions. Of what the giants knew, 93 to 94% arrived.
- The giant is marked a little more strictly: its first choice must spell one of three accepted answers word by word. The small model writes freely, and an accepted answer has to be in what it wrote.
- The 253 B model knew fewer of these facts than the 70 B one (78 against 99 of the same 200). It was cut out of a 405 B model and trained for reasoning, and it often began with "The". Bigger is not always better for facts.

**Everything together, as a user has it:** the small model as one 1.9 GB file in llama.cpp, the bank, and names that are found automatically. All 514 questions of the exam, each in a wording that was never taught: **112 right alone, 244 with called neurons.** All 466 names that are in the bank were found. The middle answer took 2.4 seconds on 2 processor cores, 2.2 without neurons. Three times a part of another name was called by mistake ("Home" in "Sweet Home"), and in ten cases a neuron turned a right answer into a wrong one.

## Can the small model use a called neuron, or only repeat it?

Only facts that a giant knew and the small model didn't. A neuron was pressed with three short English questions per fact, so none of the forms below was taught.

| | Small model alone | With the called neuron |
|---|---|---|
| Short answer, new wording | 22 of 207 | **186 of 207** |
| Normal chat, full sentences | 55 of 207 | 148 of 207 |
| Asked in Spanish | 15 of 115 | **97 of 115** |
| Asked in French | 12 of 115 | 88 of 115 |
| Asked in German | 13 of 115 | 85 of 115 |
| Choose between two answers (half right by luck) | 99 of 137 | **131 of 137** |
| Two names in one question, both answers right | 0 of 57 | 30 of 57 |
| Two steps: the capital of the country where a place is | 2 of 15 | 8 of 15 (10 with the fact written into the question) |
| Write the Python import line for a function | 5 of 29 | 17 of 29 |
| "Is it this person?", yes or no | 156 of 238 | 171 of 238 |
| Repeat a sentence that has the name in it | 240 of 240 | 239 of 240 |

So it is more than repeating. The two-step questions show it best: nobody taught the capital, only the country. Yes-or-no questions hardly get better.

In normal chat it helps when a name calls its neuron again each time the small model writes it: 34 instead of 31 of 48 right. `ask.py` does this.

## New questions that nobody has answered

In the exam above we had the accepted answers, so the giant could go through all their words at once and we only checked whether they were its own choice. For a new question nobody has the answer. The giant would have to write it, and a stream gives one word per reading.

[night.py](night.py) needs fewer readings. The small model writes a draft first. The giant reads all drafts at once and shows its own best word at every place. The first word that it wants to change is corrected, and the small model writes on from there. A real example:

    Who was the producer of Feast?
    reading 1     draft: Michael Dougherty     the giant wants: Matt
    reading 2     draft: Matt Lieberman        the giant wants: Matt Damon
    reading 3     draft: Matt Damon            the giant agrees: finished

Every word of a finished answer is the giant's own choice. For facts that a giant knew, nearly all answers are finished after three readings: 159 of 166 (70 B) and 177 of 181 (253 B), counted from our notes with [drafts.py](drafts.py). Where the giant is unsure, it takes longer. Word by word it would take 4.5 and 4.2 readings on average, with drafts it takes 1.9 and 1.7. Small models that write ahead for big ones are a known trick, see [5-batches](../5-batches).

**The real test:** 100 random questions about names that were never used here, typed once, without their answers. The 70 B model was read three times (13, 13 and 10 minutes, 139 GB each, nothing stored). 79 answers were finished and pressed in 6 minutes. The accepted answers were only opened for marking, and all three are marked by the same rule.

| 100 new questions | The wording that was typed | New wording 1 | New wording 2 |
|---|---|---|---|
| Small model alone | 21 | 18 | 20 |
| With its new neurons | **39** | **38** | **37** |
| The giant's own answer | 39 | 39 | 39 |

The whole way from the list of questions to the neurons took 43 minutes on 2 processor cores. The 21 answers that were not finished wait for the next night, and until then the small model answers these names alone. With only the 66 neurons of which the giant was at least half sure, which is the rule for our bank, the numbers are 40, 38 and 37. These 66 are in [bank_new/](bank_new). Through the finished product, with the compact small model and names that are found automatically, new wording 1 goes from 19 to **39 of 100**.

## What it costs

| Measured on 2 processor cores, no GPU | 70 B | 253 B |
|---|---|---|
| Came by over the internet, once | 139 GB | 647 GB (its four widest layers are read more than once) |
| Written to disk | nothing | nothing |
| Most memory used | 6.5 GB | 9.1 GB |
| Time | 46 minutes for 324 questions | 2 hours 36 minutes for 414 questions |

Pressing took about 4.5 seconds per fact on the same computer. So this small computer can press about 3,000 facts a day from the 253 B model, or 6,600 from the 70 B model.

A rough estimate, not a measurement: a million names with three facts each from the 253 B model would take about 5 hours on a server with 8 H100 cards, if they reach 30% of their top speed. The bank would be 3 GB. A question would still call only the 3 KB of its own name.

## What we tried first, and why it failed

Calling a normal model's **own** neurons. These runs used small normal models, 3 B and 8 B, so that many variants could be tested. The scripts and logs are in [tried/](tried), kept as they were run.

| Idea | Neurons used per word | Facts kept |
|---|---|---|
| Every neuron gets a usual value and is only called when it strays from that (3 B, 125 facts) | 3% | 2 to 5% |
| | 12% | 56 to 59%, but one question then touches 78 to 84% of all neurons |
| | 25% | 86%, and one question touches 95% |
| A straight-line shortcut at home plus the neurons that stray most (3 B, 105 facts) | 12% | 37% |
| Save only at the name, everything else complete (8 B, 140 facts) | 10% | 41% |
| | 30% | 71% |
| Hand the 8 B model's inner state at the name to the 3 B model, translated by a straight line | none | at most 13% of the 134 facts that only the 8 B model knew |

Knowledge in a normal model is spread out. That is why the parts have to be **made**, not found.

## Limits

- **Facts about names only.** Writing code, maths and style don't hang on a name. For those, the ways in [5-batches](../5-batches) and [6-only-what-is-needed](../6-only-what-is-needed) remain.
- **Nobody can call what was never asked.** The names and questions must be on the list before the reading. A new name waits for the next night of readings.
- **The giant's mistakes come along.** In the bank we leave out rows of which the giant was less than half sure. That helps, but doesn't catch everything.
- **The whole answer of the giant is needed.** With only its first word, 33 instead of 49 of 51 facts arrive. That is why a new question takes about three readings.
- **Other facts about the same name can break.** Of 42 such facts that the small model knew alone, 25 stayed right with the neuron, and 16 others became right. A second kind of lesson, its own answers to other questions about the name, helped in a small test: 15 of 22 stayed right instead of 12 ([keep_test.py](keep_test.py)). It isn't in this bank yet.
- **More facts in one neuron need more work.** Three real facts per neuron went well: 39 of 40 arrived. With invented facts, which no model can guess, five per neuron needed 45 steps for 26 of 30 right. With 15 steps it was 15 of 30, and with ten facts per neuron 16 of 60 ([capacity.py](capacity.py)).
- **Names can be ordinary words.** "Her" and "Nine" are films in this bank.
- **One bank fits one small model.** The notes of the giants are in [notes/](notes) (0.4 MB). They can be pressed for another Llama 3 model without reading the giants again.
- A short text note with the same fact would also do the job, and it is smaller. A neuron adds no words to the question and lives inside the model, which is the point of this project.

## Who did something like this before

The building blocks are known. Please don't quote this page as an invention.

| Work | What is the same | What is different here |
|---|---|---|
| [Knowledge Prompts](https://arxiv.org/abs/2210.04726) (2022) | one trained prompt per name for a frozen model | the facts came from Wikidata, not from a giant model |
| [Atlas-DKI](https://doi.org/10.5281/zenodo.24576010) (November 2026) | one vector per name, put in at the last word of the name, kept in a table | invented facts, no giant model |
| [Adapter bank for a knowledge graph](https://arxiv.org/abs/2608.25489) (August 2026) | a bank with one set of parameters per name | 10.4 MB per name against 3 KB here; facts from a database |
| [Entity cells](https://arxiv.org/abs/2604.01404) (April 2026) | shows that in Qwen2.5-7B one early neuron can bring back what the model knows about a name | looks inside one model and moves nothing to another |
| [The Brain That Goes Quiet](https://arxiv.org/abs/2606.12154) (June 2026) | a big model works beforehand, a 1 B model answers later | stores texts, not parameters |
| [Hierarchical memories](https://arxiv.org/abs/2510.02375) (2025) | a small model fetches parameter blocks for each question | the bank is trained from text together with a new model |
| [AirLLM](https://github.com/lyogavin/airllm), [Stream Agent](https://github.com/Yato-Works/Stream_Agent) | run models that are bigger than the memory, piece by piece | they run the giant for every answer |

We found nobody who reads a frozen normal giant as a stream, without storing it, and turns it into one small callable neuron per name for a small chat model. That is the result of a search on 30 December 2026 in arXiv, OpenAlex, Zenodo records, GitHub and the web, not a proof. If you know such work, please open an issue.

How they were read: Entity cells, the adapter bank and The Brain That Goes Quiet through passages of their text, the others through abstracts or automatic summaries.

## Run it

Ask, with the bank on the internet (needs about 4 GB of memory and 3 GB of disk):

    ./build.sh
    python3 ask.py "I watched Kes yesterday. Who wrote its screenplay?"
    python3 ask.py --alone "I watched Kes yesterday. Who wrote its screenplay?"

Do it yourself (needs `pip install torch numpy tokenizers`, about 10 GB of memory and a fast connection). Steps 2 to 5 also work without step 1, because our notes of both giants are included.

    python3 read_big.py unsloth/Llama-3.3-70B-Instruct L70 300          # 1. read the giant once
    python3 press.py L70 L70 300                                        # 2. press its facts into neurons
    python3 examine.py L70 L70 300                                      # 3. the exam
    python3 more.py L70 L70 300                                         # 4. can the small model use them?
    python3 make_bank.py bank L70:L70:300 U253:U253:200,30,50,50        # 5. pack them

New questions of your own, one per line, with the name in square brackets, for example `Who wrote the Malayalam novel [Chemmeen]?`. This does everything, from three readings to new rows in the bank:

    python3 night.py my_questions.txt mine 3 unsloth/Llama-3.3-70B-Instruct bank

For the 253 B model: `python3 read_big.py nvidia/Llama-3_1-Nemotron-Ultra-253B-v1 U253 200,30,50,50 "detailed thinking off"`. Every answer of every run is in [results/](results).

Built with Llama. The rows were made from what [Llama 3.3 70B](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) and [Llama 3.1 Nemotron Ultra 253B](https://huggingface.co/nvidia/Llama-3_1-Nemotron-Ultra-253B-v1) said, so their licences apply to the bank. The random questions come from [PopQA](https://huggingface.co/datasets/akariasai/PopQA).
