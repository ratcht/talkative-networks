# Latent channels: ensembling frozen models through their activations

## tl;dr

We train small channels that let frozen models read each other's activations
and write into each other's residual streams before they answer. These latent
channels outperform standard ensembling methods, and can even get right inputs
that every model in the ensemble gets wrong. They also raise open questions
about which tasks actually need models to share what they know.

📄 Report, 💻 Code

*Figure 1. A latent channel between three frozen models. Each model trained on
one digit dataset (MNIST, SVHN, USPS), and none saw MNIST-M. Averaging their
answers scores 40%, and no method that combines their answers can pass 63%.
With a latent channel, they reach 80%.*

## Introduction

There are now thousands of pretrained models, and combining them is an open
problem. The standard methods act only on outputs: averaging predictions,
routing each input to one model, or learning a gate that weights their
answers. However, recent work on LLMs has shown that models can use each
other's internal activations directly, for example by passing embeddings
instead of tokens, or by patching one model's activations into another.

So far, this work has connected two models, in one direction, for a single
exchange. In this work, we instead study an ensemble of frozen models joined
by a latent channel: a small trained module that reads each model's
activations at one layer, mixes them across models, and writes the result
back into each model's residual stream at a later layer. The models then
answer as an ordinary ensemble, effectively seeing each other's intermediate
work before committing to an answer.

We train latent channels on groups of three frozen models in four
image-classification settings, then compare them with bagging and with a
learned gate of the same size. We find that latent channels outperform both
in every setting where we ran them. Notably, a channel can turn three copies
of the same model into a working ensemble, which no output-level method can
do, since those leave the models unchanged.

We also find that what the channel learns depends on how the models differ.
When each model is an expert on a different domain, the problem looks more
like routing than like sharing information. This suggests that the tasks
where latent channels help most are ones where each model holds a different
part of the answer. Overall, we see latent channels as a complement to
routing and model merging for combining pretrained models, and we close with
the open questions this raises.
