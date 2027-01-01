# Skills, and facts without a name

**The question.** [Folder 8](../8-one-neuron-per-name) can call a neuron only for a fact that belongs to a name: in "Who wrote Chemmeen?" the name is the key. A sum, a line of code or "What is the young of a hawk called?" has no name in it. Can those be called too, from a normal giant model that is never stored here?

**The short answer.** Yes, for 15 narrow skills and for facts from a quiz. Four things changed:

1. **The meaning is the key.** While the small model reads a question, a pattern lights up inside it. If the same thing is asked in other words, nearly the same pattern lights up. That pattern calls the part.
2. **A fact is one new neuron, a skill is a small part.** A nameless fact is still one row of 3,072 numbers. A skill like "write a cron line" needs more: 4 million numbers, a 4 MB file.
3. **A skill is pressed from solutions, not from answers.** The giant streams past and corrects solutions of practice tasks with its red pen.
4. **Say it in short first.** The small model then practises alone with many everyday sentences. It learns to say the task in its short form and then to solve that. Programs check every answer.

        70 B giant on Hugging Face ──► a few pieces in memory ──► corrects all drafts at once ──► dropped ──► next pieces      a few evenings
        corrected solutions ──► pressed into one small part per skill ──► practice, checked by programs ──► the bank          once per skill
        any question ──► its meaning calls a name, a fact, a skill, or nothing ──► the frozen small model answers              every question

Both models stay frozen. The small one is Llama 3.2 3B, the giant is Llama 3.3 70B (a normal model, no experts), read in 4 bits from Hugging Face. Everything ran on 2 processor cores without a GPU. Built with Llama.

## Results

### The hard test: questions the way people ask them

150 new questions, ten for each skill, every one with its own sentence ("It is five to seven. Tell me the degrees between the clock hands."). They were written before the final parts existed and used once. The system finds the part itself. Programs check the answers: SQL is run on tables, patterns are tried on strings, sums are worked out. All three columns may use the pocket calculator.

| | Questions | Small model alone | First bank | Final bank |
|---|---|---|---|---|
| Maths: remainders, sums of rows, working together, clock angles | 40 | 16 | 18 | **39** |
| Code: SQL, patterns, cron, dates, Python, pandas | 60 | 29 | 34 | **44** |
| Letters and logic: last letters, counting letters, swaps, Roman numbers, secret writing | 50 | 18 | 18 | **41** |
| All | 150 | 63 | 70 | **124** |

The first bank was pressed from lessons in only two sentence patterns. The final one practised in many.

### The same skills in the exam form

300 tasks with new numbers in four sentence patterns that were never pressed, with the right part given: small model alone 113, first bank 219, **final bank 262**. Maths 79 of 80, code 101 of 120, letters and logic 82 of 100.

### Facts without a name

300 quiz questions from TriviaQA that have no name in them.

| | Small model alone | With called neurons | The giant itself |
|---|---|---|---|
| The question as it was read by the giant | 190 | **238** | 241 |
| 124 questions asked in other words, checked by hand before the test. Only facts that the giant knew and the small model answered differently | 59 | **118** | 124 |

### Everything mixed

719 questions, shuffled. Nobody tells the system what a question is about. It decides by itself whether to call a name, a fact, a skill or nothing.

| | Questions | Alone | With the bank |
|---|---|---|---|
| Names (from folder 8) | 100 | 18 | **39** |
| Facts without a name | 149 | 57 | **104** |
| Skills (40 of these tasks belong to kinds without a part) | 190 | 65 | **142** |
| Nothing in the bank: other tasks, other quiz questions, word problems | 280 | 168 | 164 |
| All | 719 | 308 | **449** |

15 answers that were right alone became wrong.

## Does the meaning really find the right part?

- **Skills:** 148 of the 150 everyday questions called their own skill, none a wrong one. The two others called nothing. The key of a skill is worked out from its practice tasks and about 1,350 counter-examples with one small equation ([skillkeys.py](skillkeys.py)). With the simple mean of the practice tasks as the key it was 105 of 150.
- **Facts:** 119 of 124 questions in other words found their own neuron. Of 545 other questions, 2.8% called something by mistake, mostly sisters like "female bear" and "female skunk". A second look by the small model keeps most of them apart. It answers "Do both questions ask the same?"
- **Requests that should call nothing:** 3 of 30 new ones called a part. All three were questions *about* something in the bank, such as "What is a pandas DataFrame?". After the test the keys got 187 more counter-examples of this sort. All test questions still call exactly the same parts as before, and now 2 of the 30 call one.
- Nothing is called before the question has been read, so a called part can't disturb the key.

## Checks that it isn't luck

These ran with the first bank, on 20 kinds of tasks in the exam form.

| On the same new tasks | Right |
|---|---|
| Small model alone, without the calculator | 127 of 384 |
| Small model alone, with the calculator | 133 of 384 |
| With the part of **another** skill | 121 of 384 |
| With its own part (five kinds had none) | **239 of 384** |
| The giant's worked examples as text in front of each question, no part (18 kinds) | 185 of 360 |
| The same 360 tasks with the called part | **237 of 360** |
| One shared part for all six code skills | 92 of 120 |
| Six separate parts, pressed from the same solutions | 93 of 120 |

The last two rows are honest news: for a handful of related skills, one shared part is as good. Separate parts matter when skills are added, fixed or removed one by one.

## How a skill is pressed

1. **An evening of the giant** ([evening.py](evening.py)). The small model writes drafts for practice tasks. The giant streams past, layer by layer, and reads all drafts at once. At the first word that it wouldn't write, it puts its own. After a few readings the solution is complete. Nothing of the giant is stored. Its notes about our own texts sit in a scratch file of up to 10 GB during the evening.
2. **The rule first.** The giant was asked to write one line with the rule and then small steps. Short solutions in one fixed form teach far better than its usual long talk.
3. **Pressing** ([rounds.py](rounds.py)). At every word the part learns the giant's best words with their chances.
4. **Practice, checked by programs** ([practise.py](practise.py), [varied.py](varied.py), [teach.py](teach.py)). The small model solves practice tasks with its new part. Right solutions become new lessons: the same task is asked in an everyday sentence, and the lesson begins with "In short:" and the plain form of the task. This made the biggest difference. On 144 everyday questions that we used while building, nine skills went from 61 to 124 right.
5. **Back to the giant.** 137 code tasks that practice could not solve went to the giant for one more evening. It solved 97 of them, and these became lessons too.
6. **The gate** ([gate.py](gate.py)). A part enters the bank only if it helps on held-out practice tasks.
7. **The pocket calculator** ([calc.py](calc.py)). When the model writes a sum and "=", the exact result is put there. Without it, the part knew the way and slipped in the sums. It also closes up letters ("p-r-c" becomes "prc").

For the three letter skills (last letters, counting letters, secret writing) neither model is a good teacher. There a small program wrote the practice solutions ([letters.py](letters.py)).

## What it costs

| Measured on 2 processor cores, no GPU | |
|---|---|
| One reading of the giant | 38 GB over the internet, 3 to 15 minutes. The first one of an evening takes up to 50 minutes, because it reads every text from the beginning |
| All four evenings: 1,045 texts (practice tasks of 20 kinds, 300 quiz questions, 240 science questions) | 31 readings, 6.2 hours, 1.2 TB flowed past, nothing of it stored |
| Pressing 15 skills and 149 facts, all rounds | 3.4 hours |
| Practice | 1.4 hours |
| A skill in the bank | 4.0 MB |
| A nameless fact in the bank | about 6 KB with its key |

## What did not work

- **The giant's own neurons.** See folder 8: knowledge in a normal model is spread out, so the parts have to be made.
- **Correcting the small model's own plain drafts once.** The parts copied the giant's wordy style and lost their way: 121 of 400 right, against 134 alone.
- **Letting the small model reword the lessons itself.** On 150 everyday questions the bank got 73 right instead of 77. Its rewordings stay too close to the original.
- **Asking the small model to put a free question into the short form, without practice** ([tried/plainly.py](tried/plainly.py)). It changes the meaning: 18 of 45 right instead of 25. With practice it is the key step.
- **Bare patterns.** With lessons like `%d.%m.%Y` the date skill fell to 6 of 16. With `d.strftime("%d.%m.%Y")` it got 14 of 16. What the small model knows hangs on the Python around it.
- **Gentle pressing of facts.** The neuron needs a big step (0.15 instead of 0.02) and the right place, the last word of the prompt after layer 20.
- **Brackets, long binary numbers and arrangements.** In the first round the small model lost its place in them, with and without parts. We did not try them again.

## Limits

- **The 15 skills are narrow:** cron lines, not "programming"; clock angles, not "geometry".
- **A skill needs practice tasks and a program that checks them.** For code and maths that is easy. For "write a kind letter" it isn't.
- **A new skill needs a few hours** on this computer: an evening of the giant, practice and pressing.
- **The everyday questions were written by us**, not collected from users, and the practice sentences come from the same hand. No test sentence was used for practice.
- **Code gained least:** 44 of 60, where the small model alone already had 29.
- **One bank fits one small model.**
- A skill part can also be trained on a data set in the usual way, without any giant. What this folder shows is that a normal giant can be the teacher on a computer that can't hold it.

## Who did something like this before

The building blocks are known. Please don't quote this page as an invention.

| Work | What is the same | What is different here |
|---|---|---|
| [NullSlot](https://arxiv.org/abs/2612.34879) (21 December 2026) | skills as small parts that are off by default and are called from the model's own early state | a 27 B model, skills only; no giant read as a stream, no facts |
| [The Router Within](https://arxiv.org/abs/2609.15982) (2026) | the model's own state chooses the skill | chooses among skills given as text |
| [Context distillation as latent memory](https://arxiv.org/abs/2605.28889) (2026) | one small part per document, found by search | the teacher has the same size as the student |
| [Skill-to-LoRA](https://arxiv.org/abs/2606.16769) (2026) | one part per skill, with wrong-part and shared-part checks | no calling by meaning |
| [LoRAuter](https://arxiv.org/abs/2601.21795), [LoRA-Mixer](https://arxiv.org/abs/2507.00029) | choosing among many small parts | parts trained from data sets |
| [On-policy distillation, a survey](https://arxiv.org/abs/2604.00626) | a big model corrects what the small one writes | the big model fits into memory there |
| [AirLLM](https://github.com/lyogavin/airllm) | runs models that are bigger than the memory | runs the giant for every answer |

We found nobody who does the whole chain: a normal 70 B model read as a stream without storing it, on 2 processor cores, and one bank for names, nameless facts and skills. That is the result of a search on 31 December 2026 in arXiv, OpenAlex, Zenodo records, GitHub and the web, not a proof. If you know such work, please open an issue.

## Run it

Ask, with the bank from this folder (this research version needs about 14 GB of memory):

    pip install torch safetensors tokenizers numpy pandas pyarrow
    python ask.py "I have 5000 screws and every box holds 48. How many are left over?" "How many r's are in strawberry?" "Which word means the young of a hawk?"

The small model is read from Hugging Face. To make your own skill, write a task generator and a checker like those in [kinds.py](kinds.py) and [varied.py](varied.py), then

    python get_data.py                                                    # three public sets of questions
    python evening.py e1 7 solve:12:5                                     # the giant solves practice tasks, 7 readings
    python rounds.py press p1 e1 lora 8-27 4 6 3 0.001 0.0005             # press
    python teach.py va1 p1 40 61                                          # practice in everyday words
    python rounds.py press p2 va1 lora 8-27 4 2.5 4 0.0008 0.0004 p1 "" most=1
    python gate.py g1 8 73 p1,p2 "" varied                                # which part is better on held-out practice tasks?

These scripts were written for this one computer. Expect to read them before you use them.

## Files

| File | What it does |
|---|---|
| [kinds.py](kinds.py) | 34 kinds of tasks, endless new ones of each kind, and the programs that check the answers |
| [varied.py](varied.py) | 15 skills in many everyday sentences, each task with its short form |
| [net.py](net.py), [calc.py](calc.py) | the frozen small model with sockets for called parts, and the pocket calculator |
| [giant.py](giant.py), [writer.py](writer.py) | the giant as a stream, and its red pen |
| [worked.py](worked.py), [evening.py](evening.py), [addgiant.py](addgiant.py) | the evenings |
| [learn2.py](learn2.py), [mock.py](mock.py), [rounds.py](rounds.py), [merge.py](merge.py) | pressing and testing parts |
| [practice.py](practice.py), [practise.py](practise.py), [reword.py](reword.py), [teach.py](teach.py), [letters.py](letters.py), [gate.py](gate.py), [choose.py](choose.py) | worked examples, practice, lessons in everyday words, the gate to the bank |
| [facts2.py](facts2.py), [factscan.py](factscan.py), [tofacts.py](tofacts.py) | facts without a name |
| [keys.py](keys.py), [skillkeys.py](skillkeys.py), [judge2.py](judge2.py), [keytest.py](keytest.py) | the key by meaning, and the second look |
| [save_bank.py](save_bank.py), [ask.py](ask.py), [bank/](bank) | the bank and asking |
| [free_exam.py](free_exam.py), [everyday.py](everyday.py), [everyday2.py](everyday2.py), [mixed.py](mixed.py), [calls.py](calls.py) | the questions in everyday words, the mixed exam, and questions that should call nothing |
| [notes/](notes), [results/](results) | the lab book, the giant's solutions, all answers |
| [tried/](tried) | what was dropped |

The bank was made from what [Llama 3.3 70B](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) wrote and fits [Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), so their licences apply to it. Questions: [TriviaQA](https://huggingface.co/datasets/mandarjoshi/trivia_qa), [SciQ](https://huggingface.co/datasets/allenai/sciq) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k), fetched with [get_data.py](get_data.py). Everything else is made by the programs here or written by hand.
