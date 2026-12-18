# MiniPLE presentation, Fri Dec 18: speaking plan (8 minutes)

Version 5 (Dec 18): slide 6 chart adds our second control seed (gold line). Version 4 (Dec 17): M2's final slides 3-4 ("The rule did not change" moved from slide 3 to slide 4); M1's part in simpler English (B1); "all five RTX 3090s" instead of "every machine".

| Speaker | Slides | Time | Words |
|---|---|---|---:|
| M1 | 1, 2 | 0:00–2:00 | 167 |
| M2 | 3, 4 | 2:00–4:00 | 252 |
| M3 | 5, 6 | 4:00–6:00 | 201 |
| M4 | 7, 8, 9 | 6:00–8:00 | 200 |

About 810 spoken words in total, about 6.5 to 7 minutes at a calm pace, which leaves time for the hand-overs.

The demonstration (slide 7) shows the recorded output of `scripts/evaluate_loss.py`; it is not run live.

## Slide 1: Bigram-indexed per-layer embeddings
**M1, 0:00–0:20**

Good morning. We are a team of four. We worked on Track A of the MiniPLE challenge, where the goal is to get a lower loss with the same number of training tokens.

## Slide 2: Half of each layer’s embedding comes from the token pair
**M1, 0:20–2:00**

MiniPLE has 18 layers. In every layer, each token gets a small embedding of 64 numbers, and it comes only from the current token. But a token often depends on the token before it. For example, “York” after “New” is not the same as “York” alone. So our idea is simple: 32 numbers still come from the current token, and the other 32 come from the pair of tokens. There are about one billion pairs but only about 33 thousand rows, so a hash puts each pair in a row, and some pairs share a row. Other works add a new table for pairs. We did not: we split the table we already had, so the model keeps the same size. We also ran an ablation, with all 64 numbers from the pair.

## Slide 3: Only one thing changes, and the rule was fixed in advance
**M2, 2:00–3:00**

Thank you. A fair test means that only one thing changes: the bigram part. With it turned off, our code gives exactly the same outputs as the course code. Everything else is held fixed: about three billion training tokens, the same data, checked byte by byte against the course hashes, the same schedule, optimizer and evaluation. The control is the course’s supplied model. Its loss, the model’s prediction error, so lower is better, was re-measured on all five of our RTX 3090s and matched the supplied value exactly. Before any full run we fixed the rule: two short control pilots differed by 0.0016, so the threshold took its floor, delta equals 0.005.

## Slide 4: Pilots first, then four full runs on rented GPUs
**M2, 3:00–4:00**

We started with four short pilots of 0.4 billion tokens on Modal. Two of them were controls with different seeds: their difference, 0.0016, went into the delta rule. The candidate and the ablation showed no advantage at that budget, but trained stably, so we went on. Then the three pre-registered full runs on Vast: the candidate with two seeds and the ablation, each on one RTX 3090 for about ten to eleven hours, with no interruptions. We also ran a causality test: an off-by-one error would let the model see the next token, which is the answer it must predict. The test changes only future tokens and checks that earlier predictions stay the same. After the results, we added one more control run with another seed. The rule did not change. In total, about 57 GPU-hours and 18 dollars. M3.

## Slide 5: The candidate is lower, but by less than δ
**M3, 4:00–5:00**

Thank you. These are the final validation losses after three billion tokens; lower is better. The supplied control is at 3.00824. Our primary candidate reaches 3.00419, so 0.0041 lower, and the second seed is very close, 0.0035 lower. The ablation, with only pair lookups, is almost at the control: replacing the current-token lookup completely does not help. All three runs end below the control, but our rule asked for at least 0.005. The primary gain, 0.0041, is smaller, so by our own rule the verdict is inconclusive: no effect detectable at this budget.

## Slide 6: A second control seed moved the loss by 0.0026
**M3, 5:00–6:00**

The curve shows the difference from the control during training: after 1.5 billion tokens both candidates stay below it, near the edge of the shaded band. But these points reuse the same validation sequences, so they are not independent. What matters is the noise between training runs. So I trained a second control with another seed, same code and data: it is the gold line. It also stays below zero for most of training. Its final loss differs from the supplied control by 0.0026, the same order as our gains of 0.0035 to 0.0041. With the runs we have, we cannot separate the effect from seed noise. M4.

## Slide 7: Anyone can re-score our checkpoint with one command
**M4, 6:00–6:30**

Thank you. This is one reproducible evaluation: the course script loads our final checkpoint, whose hash we publish, and computes the full-vocabulary loss on the frozen validation file. The output is exactly the number in our table. The same command on the supplied control gives its supplied value on all five RTX 3090s we used. [Run it live only if a GPU is ready; otherwise show this recorded output.]

## Slide 8: Where it fails: token pairs that are rare in training
**M4, 6:30–7:20**

Where does the method fail? For token pairs that never appear in a 100-million-token training sample, about 6.6 percent of positions, all three runs are worse than the control. A pair that was never trained lands in a row trained for other pairs, so the layer gets a vector that means something else. Still, the model does use these channels: zeroing them at evaluation raises the loss by 0.022, far more than the gain. The information is used, but its net benefit is small.

## Slide 9: A small gain we cannot yet separate from seed noise
**M4, 7:20–8:00**

To conclude: at the same size and budget, the bigram split lowered the loss by about 0.004, inconclusive under our pre-registered rule. A second control seed moved the loss by 0.0026, the same order, so we can neither claim nor reject an improvement. The next step is several full-budget seeds of both arms. Thank you, we are happy to take questions.
