# Results digest (auto-generated; rules: 95% CI excludes 0)

Pairs analysed: 8  |  total clips: 511,532

CV grouping per pair: ASVspoof 2019 LA [ASV19-trained]: speaker(67); ASVspoof 5 [ASV19-trained]: speaker(737); EmoFake [ASV19-trained]: sentence(1737); In-the-Wild [ASV19-trained]: speaker(54); ASVspoof 2019 LA [ASV5-trained]: speaker(67); ASVspoof 5 [ASV5-trained]: speaker(737); EmoFake [ASV5-trained]: sentence(1737); In-the-Wild [ASV5-trained]: speaker(54)

- **Active-speech gating vs base:** significantly better on 4/8, worse on 1/8, not significant on 3/8.
- **Non-pad pooling vs base:** significantly better on 3/8, worse on 2/8, not significant on 3/8.
- **Cue fusion (grouped CV) vs active:** significantly better on 3/8, worse on 0/8, not significant on 5/8.
- **Cue fusion (zero-shot LODO) vs active:** significantly better on 1/8, worse on 5/8, not significant on 2/8.
- **Physical-cue fusion vs GENERIC-5 fusion:** significantly better on 1/8, worse on 2/8, not significant on 5/8.
- **Physical-cue fusion vs MFCC-26 fusion:** significantly better on 1/8, worse on 4/8, not significant on 3/8.

- **Rescue (in-domain, grouped CV):** cue score beats chance on the detector's errors for 5/8 pairs.
- **Rescue (zero-shot LODO):** beats chance for 4/8; BELOW chance for 2/8 (direction flips).
- **Orthogonality:** max |Spearman rho| between any cue and the detector logit (within class) = 0.52; median = 0.12.

## Reproduction check vs published ProSDD EER
- ASVspoof 2019 LA [ASV19-trained]: ours 0.38% vs published 0.42%  (n=70,145)
- ASVspoof 5 [ASV19-trained]: ours 16.16% vs published 16.14%  (n=138,254)
- EmoFake [ASV19-trained]: ours 3.61% vs published 3.70%  (n=17,120)
- ASVspoof 2019 LA [ASV5-trained]: ours 18.76% vs published 19.04%  (n=70,181)
- ASVspoof 5 [ASV5-trained]: ours 7.24% vs published 7.38%  (n=138,250)
- EmoFake [ASV5-trained]: ours 25.15% vs published 25.06%  (n=17,120)

## Confidence strata (lowest-confidence bin)
- ASVspoof 2019 LA [ASV19-trained]: detector error 2.7% in the least-confident bin; cue AUROC there = 0.701 [0.693, 0.709]
- ASVspoof 5 [ASV19-trained]: detector error 30.7% in the least-confident bin; cue AUROC there = 0.588 [0.578, 0.599]
- EmoFake [ASV19-trained]: detector error 15.3% in the least-confident bin; cue AUROC there = 0.793 [0.779, 0.809]
- In-the-Wild [ASV19-trained]: detector error 36.6% in the least-confident bin; cue AUROC there = 0.565 [0.554, 0.578]
- ASVspoof 2019 LA [ASV5-trained]: detector error 44.0% in the least-confident bin; cue AUROC there = 0.522 [0.509, 0.533]
- ASVspoof 5 [ASV5-trained]: detector error 29.4% in the least-confident bin; cue AUROC there = 0.538 [0.531, 0.546]
- EmoFake [ASV5-trained]: detector error 47.0% in the least-confident bin; cue AUROC there = 0.632 [0.609, 0.659]
- In-the-Wild [ASV5-trained]: detector error 22.0% in the least-confident bin; cue AUROC there = 0.643 [0.628, 0.661]
