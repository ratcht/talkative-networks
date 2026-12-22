# Shortlist of our results for the post

> **Superseded by `experiments-fact-sheet.md` (2026-12-22).** Kept as the
> record of how the four-beat story was chosen. Where the two differ, the fact
> sheet is right. Two things have changed since this was written: every report
> and study page named below is now in git on this branch, and the oversampling
> study has a second result this list lacks (fact sheet, section 6.3).

Written 2026-12-21. "Our" results are the Fashion-MNIST studies (channel ladder,
degenerate cases, oversampling diversity) and the CIFAR-100 studies. The digits
and PACS results are not listed here.

- Numbers are test accuracy, in points, averaged over trial seeds, unless noted.
- `self` is the same trained add-on with each expert hearing only itself.
- "Where" names a place in the story as `outline.md` numbers it.
- Each number was read from the source named under the item on 2026-12-21. Paths
  under `docs/reports/` are in the working tree (untracked). The two Fashion-MNIST
  reports are on branch `oversampling-diversity-experiment`.

## Against the tentative narrative

Your tentative narrative (2026-12-21): the first ensembling results, then "can't
beat `self`", then "can beat `self`, but not in a practical setting". The results
below sit on it like this, with one beat added between the second and third:

| beat | results |
|---|---|
| 1. The channel beats combining answers | the Fashion-MNIST headline (in result 1), result 6 |
| 2. But `self` does as well | results 1 and 7 |
| added: why the group does not gain | results 2 and 3 |
| 3a. Hearing beats `self` when experts hold different information; not practical | result 5 |
| 3b. Hearing beats `self` for experts trained together with message dropout; an ordinary setting | result 4 |
| limits | results 8, 9 and 10 |

"Not in a practical setting" fits 3a: every such group is below the same experts
given whole images. It does not fit 3b, which is whole images, a standard data
set, and ahead of a deep ensemble at the same size. What limits 3b is different:
one family, about a point, and experts trained together from scratch, which is
not the frozen-models case the post opens with.

## Core: the five that carry the story

### 1. With frozen experts, hearing others adds nothing over `self`

- **Result.**
  - Fashion-MNIST, 15 trial seeds: no channel 88.22, gate 89.83, forward `self`
    90.44, `mean` 90.44, `attention` 90.40. `attention` trails `self` at all six
    read and write points.
  - CIFAR-100, 5 trial seeds: every design is within −0.53 to +0.20 of its `self`
    twin over 34 comparisons. The `self` twin alone beats bagging by 1.0 to 2.6 on
    the ViT.
- **Why mention it.** It says what the headline gain is made of. It is the most
  repeated finding we have: two data sets, three kinds of expert, about 1,660
  runs. A reader who is not told will credit the gain to the exchange.
- **Where.** Straight after the comparison with bagging and the gate (section 4),
  as "what is the gain made of?". Today it sits only in a bullet of section 6 and
  in the draft's "What's next?".
- **Status.** Holds on both data sets.
- **Sources.** `docs/studies/channel-ladder-report.md` (other branch);
  `docs/reports/v4-communicative-e0-e5/claude-opus-5-5/report.tex`.

### 2. Hearing raises each expert far more than it raises the group

- **Result.**
  - An untrained expert that hears two trained ones gains 6 (forward) and 19
    (backward) on its own accuracy; the group gains 0.2 to 0.4 (Fashion-MNIST).
  - A frozen expert whose copy of the image shows nothing gains 19.1 to 22.8 over
    `self` when it hears an expert with a clean copy; the group gains 0.0 to 2.6.
    When what it hears is taken from another image, it falls to 4–8%, below `self`
    (15–32%).
  - Experts trained together: each expert gains 0.5 to 4.9 over `self` in every
    hearing arm, while the group moves by −1.6 to +1.2 (ViT) and −3.3 to −0.1
    (ResNet).
- **Why mention it.** It is the one pattern that shows up in every study, and it
  answers the obvious objection to result 1: the channel does carry what experts
  know, yet the group's averaged answer barely moves. The degenerate-cases report
  reads it as: what the receiving expert learns, the others already knew.
- **Where.** The hinge between "the exchange works" and "the group does not
  gain". It could close your premise segment as the catch, or open the part on
  when hearing matters (section 6, mixer).
- **Status.** Seen in every study; 5 to 15 trial seeds each.
- **Sources.** `docs/studies/degenerate-cases-report.md` (other branch);
  `docs/reports/experts-with-different-inputs/claude-fable-5-2/report.tex`;
  `docs/reports/message-dropout-design/claude-fable-5-2/report.tex`.

### 3. Trained together, plain hearing loses to `self`, and the experts come to agree

- **Result.** `mean` minus `self`: −3.0 and −2.3 on the ResNet (every trial seed),
  −0.5 and −0.6 on the ViT. Each expert is more accurate alone (+1.1 ResNet, +2.8
  ViT), but averaging the three adds +0.7 instead of +4.8 (ResNet). With hearing
  switched off, or one expert removed, the ResNet group falls to 3% and 26%.
- **Why mention it.** It is result 2 at its extreme, and it is the problem that
  message dropout answers. It also shows the cost side of the idea: an exchange
  can make the experts alike.
- **Where.** Just before result 4, as the reason for message dropout. Not in the
  outline yet.
- **Status.** 5 trial seeds, 140 runs.
- **Source.** `docs/reports/v4-end-to-end/claude-opus-5-5/report.tex`.

### 4. With message dropout, hearing beats both `self` and a deep ensemble

- **Result.** Three ViTs trained together, hearing `mean` with message dropout
  0.3: 60.1% against 58.9% for `self` (+1.13) and 58.8% for a deep ensemble
  (+1.25), ahead on 10 of 10 new trial seeds. With experts a third of the size:
  +1.23 and +1.19, again 10 of 10. With hearing switched off at evaluation the
  group falls to 58.1% on validation, below `self` (58.8%).
- **Why mention it.** It is the only place where hearing others, and not the
  add-on, is confirmed to raise the group: on trial seeds that did not choose the
  design, against both references.
- **Where.** The closing result. The outline has it as one bullet of section 6,
  marked "unconfirmed, 5 seeds"; `results-notes.md` still gives the 5-seed
  numbers.
- **Caveats to print with it.**
  - One family: on the ResNet no hearing arm is ahead of `self`.
  - Experts reach about 53% alone.
  - The gain depends on which epochs are read (+0.33, +1.13, +1.46). Those three
    numbers are in my notes only and need re-deriving from the runs.
  - Experts pre-trained apart and then trained on together gain a tenth of it
    (result 10).
- **Status.** Confirmed on 10 new trial seeds, at two sizes.
- **Sources.** `docs/reports/message-dropout-design/claude-fable-5-2/report.tex`;
  `docs/reports/split-image-overnight/claude-fable-5-2/report.tex`.

### 5. When experts hold different parts of the image, hearing helps, and the same-crop control removes it

- **Result.**
  - Frozen experts, each with its own crop: `attention` adds 6.2 to the ViT group
    and 2.3 to the ResNet group. With the same crop for all three: −0.25 and
    +0.25.
  - Image split among three ViTs trained together: +1.35 on 5 of 5 trial seeds.
    The rule set beforehand asked for 2 points. At a patch an expert lacks, 0.94
    of what it hears at the first exchange comes from the expert that holds it.
  - Every such group is below the same experts given whole images (the best split
    group by 3.0).
- **Why mention it.** It is the evidence for the draft's closing claim that
  communication should matter most when each model holds a different part of the
  answer. The same-crop control is what makes it more than a guess.
- **Where.** Open questions (section 8, "which tasks need communication?"), which
  today says "not run".
- **Caveat.** A split group whose experts all hold the same third gains about as
  much (+0.99), so the report leaves "why hearing helps" undecided there.
- **Status.** 5 trial seeds; you have not yet decided whether experts with
  different inputs are in scope.
- **Sources.** `docs/reports/experts-with-different-inputs/claude-fable-5-2/report.tex`;
  `docs/reports/split-image-overnight/claude-fable-5-2/report.tex`.

## Supporting: a paragraph or a line each

### 6. The add-on turns three copies of one expert into a working group

- **Result.** Three copies: 82.65 before, 89.39 after (forward `self`); at least
  one copy is right on 94.0–95.0% of images, up from 82.65%. Three independently
  trained experts, bagged: 88.22. Hearing others never helps the copies.
- **Why mention it.** It is striking, and no method that only combines answers
  can do it. It is already in the draft.
- **Where.** Section 5, where it is now. Say there that this is the `self`
  add-on, so the result is about the add-on, not about the exchange.
- **Source.** `docs/studies/degenerate-cases-report.md` (other branch).

### 7. Attention locks on to one sender; a norm on queries and keys stops it, and accuracy does not change

- **Result.** Forward, `attention` costs about 0.1 against `self`, reproduced on a
  second machine. Stopping the lock-on did not change accuracy. `attention` never
  clearly beats `mean`.
- **Why mention it.** The draft's method already uses the norm, so the reader
  needs the reason. It also keeps the post from implying that attention is what
  makes the channel work.
- **Where.** Section 6, design choices (already a bullet there).
- **Sources.** `docs/studies/channel-ladder-report.md` and
  `docs/studies/degenerate-cases-report.md` (other branch).

### 8. Where a gate wins: experts that each know different classes

- **Result.** Fashion-MNIST experts that never saw each other's classes: the gate
  reaches 88.8% against 62.7% for the best channel arm (bagging 52.6). On
  CIFAR-100, with experts trained on disjoint classes, even exact stitches gave
  the graft nothing.
- **Why mention it.** It is the boundary of the headline. The draft says the
  channel beats the gate in every setting where they were compared; this is one
  where it loses by 26 points. It also supports the draft's own point that such
  cases are routing.
- **Where.** Limitations (section 7), or beside the PACS discussion of routing.
- **Status.** You have not reviewed the oversampling study yet. Whether the gate
  there has the same number of trained weights as the channel is not checked.
- **Sources.** `cache/oversampling_diversity/review-guide.md`;
  `docs/reports/model-grafting-overnight/claude-opus-5-5/report.tex`.

### 9. One expert cannot read another's stream without a fitted translation

- **Result.** An expert's later blocks, given another expert's stream unchanged,
  are at chance. With stitches that start from random weights, the receiving
  experts score about 1%. With stitches fitted by least squares, the graft beats
  its bypass on every trial seed, by 0.26 to 1.34 at most positions and by 3.8 in
  one setting, where it is 3.5 above the anchor alone (bagging: 9.6 above).
- **Why mention it.** It backs the draft's last sentence, that translating between
  activation spaces is where more work is needed.
- **Where.** Open questions (section 8), which already cites the +3.8.
- **Status.** 3 trial seeds.
- **Sources.** `docs/reports/model-grafting-overnight/claude-opus-5-5/report.tex`;
  `docs/reports/v4-traditional-pairs/claude-opus-5-5/report.tex`.

### 10. Experts pre-trained apart, then trained on together: hearing adds about a tenth of a point

- **Result.** Exchanging only register tokens: the group answers the same with
  hearing switched off (within 0.05). Exchanging every position: each expert is
  0.16 to 0.58 above its twin's, and the group is between 0.12 below and 0.22
  above the same experts trained on with nothing added. The closest arm is 0.11
  and 0.13 above its twin. Training on together is itself the large effect:
  50.3% to 57.0% with nobody hearing.
- **Why mention it.** It bounds result 4: the confirmed gain needed experts
  trained together from scratch.
- **Where.** Limitations (section 7), one line.
- **Status.** 10 trial seeds for the linear forms, 5 for the MLP forms; no arm
  passes its rule.
- **Source.** `docs/reports/post-training-registers/claude-fable-5-2/report.tex`.

## Held back

- **Hearing helps in a band of middling agreement** (Fashion-MNIST, backward
  `mean` minus `self` +0.91 ± 0.12, 15 of 15, at the setting where experts agree
  on 34% of images; about 0.3 to 0.4 over the best arm that does not hear). It is
  a real "when does hearing help" result, but you have not reviewed the study and
  the +0.91 partly reflects a weak backward `self`.
- **False labels.** All four cells inconclusive.
- **Variations on the confirmed design, and five experts.** Three trial seeds
  each; none passes the rule for a confirmation.
- **Width and GELU levels of the ladder.** Design detail; the outline already has
  a line.
- **Grafting positions pilot.** Null, and superseded by the overnight grafting
  runs.
- **Expert selection (task and model pairs).** Setup, not a result for readers.

## Where the current draft and these results differ

- `results-notes.md` gives the ViT result as 59.9–60.0% against 58.8%,
  "preliminary, over 5 seeds". It is now 60.1% against 58.9% and 58.8% on 10 new
  trial seeds (result 4).
- The draft's introduction says the channel beats the gate in all three settings
  where they were compared. Result 8 is a setting where the gate wins.
- "What's next?" names one exception to "whom an expert hears mattered little":
  groups with one much weaker member. Results 4 and 5 are two more.
