# Can a program see which weights are wrong?

Yes, for a question whose right answer is known. But "wrong" belongs to the question, not to the weight.

Small model: Llama 3.2 3B Instruct, layers 8 to 27, 1.95 billion weights. One computer with 2 processor cores, no graphics card. Lessons, checks and tests are those of [folder 9](../9-skills-and-facts-without-names).

[Film, 2 minutes](../../docs/videos/which-weights-are-wrong.mp4)

## How a weight gets a vote

1. Take questions of one skill with right solutions (lessons).
2. One backward pass tells for every weight if a higher or a lower number makes the right solution likelier. That is the vote of the lesson.
3. Add up the votes of all lessons. If the lessons agree, the weight is "surely wrong" for this skill (a t-test for every single weight).

## Is the map true?

| Check | Result |
|---|---|
| Two halves of the lessons vote separately. Same direction on the strongest 1% of the weights | 92% (guessing: 50%), mean of 15 skills |
| SQL: new numbers only for the surest 0.1%, written once. Left to learn on other lessons | 0.877 → 0.239 |
| SQL: changes of the 1% size in shifted places | 0.877 → 0.876 |
| Working together: surest 1% | 0.925 → 0.308; in shifted places 0.925 |

So the marked places matter and others don't. **But right answers need more than that.** With sparse changes written once, SQL stayed at 12 of 16 (alone 13) and working together fell from 5 to 2 of 16 (1% changed) and 0 of 16 (0.1% changed). After a change other weights become wrong, so the map must be drawn again.

## The skills fight

Of the weights on which at least 3 of 15 skills have a clear vote, only 20% get votes in one direction (pure chance would give 12%). For 80% one skill wants a higher and another a lower number.

Related skills agree more: among the six code skills 49% (chance 17%), among the nine others 27% (chance 14%).

## Can all corrections be written into one model?

240 everyday questions, 16 for each skill. They were seen while the bank was built, so they compare the ways with each other and are no final exam.

| | Right |
|---|---|
| Small model alone (with the pocket calculator) | 99 |
| The bank of folder 9, all 15 parts written in together | **23** |
| One joint change, calculated from all skills together (75 lessons, 4 readings) | 107 |
| The bank of folder 9, the right part called for each question | **212** |

The joint change was also written in for good, so that it acts on every word. 280 general questions (quiz, word problems, other kinds of problems): 178 right, before 168. So one corrected model is possible and did no harm here, but it gains little.

## Numbers by formula instead of training

[work.py](work.py) turns the votes into a small part (4 rows for each reading) with a natural-gradient formula: inputs and pulls are divided by what general talk uses, so general talk is spared. Then it reads the same lessons again and calculates the rest. The only thing that is tried out is the strength, on ten other lessons.

Left to learn for "working together": 0.907 → 0.360 → 0.148 → 0.060 in three readings. General talk: 0.188 → 0.187. About 2 to 20 minutes for a skill.

| Right answers, 5 skills | Alone | By formula | Pressed bank |
|---|---|---|---|
| 80 questions seen while building | 24 | 52 | 71 |
| **50 questions of the last test of folder 9** | 20 | **31** | 45 |

The last test was already used once for the bank in folder 9. Nothing here was chosen with it. The bank was pressed with more lessons and several rounds of practice, so this is no race between two methods with equal effort.

## Limits

- A vote needs a right answer. Nothing here finds wrong weights without one.
- The map holds for one model and for the moment. Another model, or the same model after a change, needs a new one.
- Layers 0 to 7 and the key matrices have no vote. The fights were counted on 5 million of the weights, with 3 lessons in each half.
- Small tests: 16 questions for a skill.
- The joint model was stopped when a reading gained less than 3%. Many small steps (ordinary training) would go further. In folder 9 one shared part for six code skills was as good as six parts.

## Who did this before

The pieces are known: votes of weights are gradients; fights between tasks are known as gradient conflict; numbers by formula are natural-gradient steps. Close work: [RESCUE](https://arxiv.org/abs/2609.36813) finds sparse circuits behind errors and tunes only those, [Math Neurosurgery](https://arxiv.org/abs/2410.16930) finds and scales weights for maths, [K-FADE](https://arxiv.org/abs/2602.10568) removes knowledge with a few Gauss-Newton steps, [NG-LoRA](https://arxiv.org/abs/2612.31559) starts a low-rank part from the same kind of formula and then trains it, [GradFix](https://arxiv.org/abs/2510.09658) keeps only the changes that agree with the votes of the target model, and [parameter decomposition](https://arxiv.org/abs/2607.13047) splits weights into mechanisms. Most of these were read only in summaries.

## Files

`core.py` the microscope · `keep.py` general talk that must stay · `pilot.py` first comparison of formulas · `wrong.py` change only the marked weights, with the control · `joint.py` one model for all skills, keeps the votes for the map · `maps.py`, `chance.py` agreement and fights · `work.py` parts by formula · `ask_dev.py`, `ask_joint.py` right answers · `results/` all outputs

    python keep.py
    python joint.py j1 6 6 16          # votes of all skills, then one joint change
    python maps.py                     # the map
    python wrong.py sql                # change only the marked weights
    python work.py s_remainder remainder 16 5 4
    python ask_dev.py out/part_s_remainder_r4.pt last
