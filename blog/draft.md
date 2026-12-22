# Latent channels: ensembling frozen models through their activations

## tl;dr

We train small channels that frozen models can use to exchange activations and write into each other's intermediate layers before they answer. These latent channels outperform standard ensembling methods, and can produce correct outputs for inputs that every model in the ensemble gets wrong, which pure routing cannot. A control in which each model receives only its own message does just as well, however, so with frozen models the gain comes from the small trained module that the channel adds to each model, and not from the exchange. Receiving the other models' messages improved the ensemble in two settings: when each model was given a different part of the input, and when the models were trained together with the channel while the other models' messages were dropped at random. We aim to continue exploring better ways to translate between models whose activation spaces differ.

<Figure 1: diagram of the setup>

*Figure 1. A latent channel between three frozen models. Each model's encoder reads its activations at layer `l_r`, the channel mixes these messages across models with attention, and each model's decoder adds the message it receives into its activations at layer `l_w`. The models then finish their forward pass, and their predictions are averaged. Only the channel is trained. Here the write layer comes after the read layer; it can also come before it, in which case the layers in between are run again.*

## Introduction

Ensembling combines several trained models to get a better answer than any one of them, but every standard method does so only at the level of their outputs. Bagging averages the members' predictions, a mixture-of-experts gate learns how much to weight each member for each input, and LLM routers send each query to whichever single model is expected to answer it best. Since no member has access to what the others computed, the ensemble can only choose between or weight answers that already exist, which means that an input every member gets wrong is almost always one the ensemble gets wrong too.

In multi-agent systems, by contrast, members exchange information before they act: agents in multi-agent reinforcement learning learn what messages to send each other (CommNet, TarMAC), and LLM agents debate or revise each other's answers over several rounds (multi-agent debate, Mixture-of-Agents). Recent work has moved this exchange from text into vectors, with CIPHER passing a probability-weighted average of token embeddings in place of the sampled token, and Communicating Activations inserting one model's intermediate activations into another model's forward pass, although in the latter the activations only travel in one direction, from one model to the other.

Here we ask whether the members of an ensemble can benefit from exchanging information in the same way, by training a small channel that reads each frozen member's activations at one layer, mixes them across members, and adds the result back into each member at another layer, after which the members finish their forward passes and their predictions are averaged as in bagging. Unlike in bagging, each member's answer can then depend on what the other members computed, and unlike in Communicating Activations, every member both sends and receives.

We train latent channels on groups of three frozen models in four image-classification settings, where we can train many ensembles cheaply and control exactly what each member knows. We find that latent channels outperform bagging in every setting, and outperform parameter-matched MoE routing in all three settings where we compared against it. <TODO: check this against the Fashion-MNIST setting with experts that never saw each other's classes, where the gate is ahead by 26 points; that study is not reviewed yet> Notably, the channel can be right on inputs that every member gets wrong: on a digit dataset that none of the members saw, the ensemble reaches 80% accuracy, while at least one member is correct on only 63% of the images.

To find out how much of this gain comes from the exchange itself, we train the same channels again with each member receiving only its own message. Nothing then passes between members, while every trained part of the channel stays in place. With frozen members this control does as well as the full channel in all four settings: on Fashion-MNIST the two are level at 90.4%, and on the digit dataset it is the control that reaches 80%. The gain therefore comes from the small trained module that the channel adds to each member, and not from one member receiving what another computed.

Receiving the other members' messages is not without effect: it raises each member's own accuracy, by around 20 points for a member that is much weaker than the others. But the members also come to agree more often, and their averaged answer barely moves. When each member is an expert on a different domain, the members' features together hold no more information about an input than the best single member's, and the problem looks more like routing than communication.

We found two settings in which the other members' messages do raise the ensemble above the control. One is when each member is given a different part of the image. The other is when three vision transformers are trained together with the channel from scratch, with the other members' messages dropped at random during training: the ensemble then reaches 60.1% on CIFAR-100, against 58.9% for the control and 58.8% for three transformers trained separately, and it is ahead of both on ten of ten seeds. Neither is the setting we started from, in which the members are trained separately, frozen, and each given the whole input. Overall, we see latent channels as a complement to routing and model merging, and we close with the open questions this raises.

## Method

Suppose we have pretrained models `M_1 ... M_N` that we wish to ensemble. This blog primarily focuses on the ensembling technique rather than on expert creation. However, it is important to note that we expect the ensemble to perform best when the experts are diverse and hold complementary information (see What's next).

The technique is meant to generalize to any ensemble: only the encoder and decoder need to change with the model's architecture. It is simplest when each model has a residual stream running through it, as in a transformer. Every layer then has the same shape, so one encoder and decoder design can connect any pair of layers, and the channel's write is added to the stream the same way each layer's output is.

For each expert, we choose a read layer `l_r` and a write layer `l_w`, and attach an encoder and a decoder to these layers respectively. The write layer can sit after the read layer (forward communication) or before it (backward communication), in which case the layers in between are re-run with the message added. The encoder and decoder are transformation operations between the layer's dimensions and the channel's inner dimension; for a ResNet, the encoder maps `(B, C, H, W) -> (B, d_hidden)`.

Then, we connect all the encoders' outputs into a channel to mix and exchange messages. For this, we chose the standard attention operation used in LLMs, with the experts as the sequence: apply `W_Q`, `W_K`, `W_V` to obtain `Q`, `K`, `V`, then compute `softmax(Q K^T / sqrt(d_k)) V`. Our modification is to apply an RMS norm (without a learned gain) to `Q` and `K` before the dot product, to avoid communication collapse, where each expert attends to a single, fixed expert regardless of the input.

Besides attention, we use two simpler choices of what each expert's decoder receives: the average of all the experts' messages, and the expert's own message only. With the second, nothing passes between experts, but each expert still has its encoder and decoder, and both are trained as before. We use it throughout as the control for the exchange: whatever it gains over bagging cannot come from one expert receiving another's message.

The encoder reads the whole activation map through `r` learned templates, giving `r` numbers per expert, and projects them to a query and key (16 each) and a value (64):

| step | shape |
|---|---|
| activations at `l_r` | `(B, C, H, W)` |
| `r` learned templates | `(B, r)` |
| query, key, value | `(B, 16)`, `(B, 16)`, `(B, 64)` |

The decoder maps the message an expert receives, `(B, 64)`, through `r` back to the full shape `(B, C, H, W)`, and adds it to the activations at `l_w`. Its last layer is initialized to zero, so before training the channel writes nothing and the ensemble is exactly bagging.

Optionally, a GELU is applied to the `r` numbers in the encoder and in the decoder. We also test a variant in which a learned linear map first translates each model's activations into each other model's own format, before they are mixed.

## Experiments

### Fashion-MNIST

- Fashion-MNIST contains 70,000 28×28 grayscale images of clothing items (shirts, sneakers, bags, etc.) in 10 classes.
- Three small CNN experts, each trained on half of the training set with its own random class mix, so that each expert favours different classes.
- The channel is trained on a separate 40% of the data that no expert saw, and compared against bagging and parameter-matched MoE routing, over 15 seeds.
- We also train channels between experts with no diversity at all: three copies of one expert, and three untrained, randomly initialized networks.

### Digits-Five

- Digits-Five is a collection of five digit-recognition datasets with the same 10 classes in different styles: MNIST (handwritten digits), SVHN (house numbers cropped from street photographs), USPS (scanned postal digits), MNIST-M (MNIST digits blended over patches of colour photographs) and SynthDigits (synthetic digits). We use the first four.
- Three experts trained on MNIST, SVHN and USPS respectively, with the ensemble evaluated on MNIST-M, which none of the experts saw.
- The channel is trained either on 8,700 labelled MNIST-M images, or on 8,700 images from the experts' own datasets only. We compare against bagging, MoE routing, and a single model of the same total size trained on all the data, over 5 seeds.

### PACS

- PACS contains about 10,000 images of the same 7 object classes (dog, elephant, giraffe, guitar, horse, house, person) in four styles: photos, art paintings, cartoons and sketches.
- Each of three experts is trained from scratch on one style, and the ensemble is evaluated on the remaining style, holding out each style in turn.
- The channel is trained on images from the experts' three styles only, and compared against bagging, parameter-matched MoE routing and a single model trained on all the data, over 5 seeds. We also train a classifier on all three experts' features, to check whether they hold complementary information.

### CIFAR-100

- CIFAR-100 contains 60,000 32×32 colour images of everyday objects and animals in 100 classes.
- Three ResNets (12 blocks, 0.9M parameters) or three ViTs (12 blocks, 1.4M parameters), each keeping a residual stream of one shape throughout.
- With frozen experts, each expert is trained on half of the training set with its own class mix, and the channel is trained on a separate 40%. We compare against bagging and against the control in which each expert receives only its own message, over 5 seeds.
- We also train three experts together with the channel from scratch (200 epochs for the ViT, 100 for the ResNet). Each expert is trained on its own loss, and after blocks 4 and 8 each adds to its stream a linear map of the average of the three experts' streams. With message dropout, each other expert's stream is left out of that average with probability 0.3 during training. We compare against the same control and against three experts trained separately, over 10 seeds that were not used to choose the design, and against a single wider expert with about the same total number of parameters.
- Finally, we give each expert a different part of the image. Frozen experts each receive their own crop, a quarter of the image, and three ViTs trained together each receive a third of the image's patches. As a control, all three experts are given the same part. Both over 5 seeds.

## What's next?

The channel improved on bagging and on parameter-matched MoE routing in every setting where we compared them, but with frozen experts it mattered little which experts communicated with each other, as an expert that received only its own message performed about as well as one that received the others'. Groups containing one much weaker expert were a partial exception: the weak expert gained from the other experts' messages, while the ensemble gained little. We think this reflects the tasks we chose rather than a limit of the channel, since in these settings every expert saw the full input, and our PACS experiments suggest that when experts are specialized by domain, each input has at most one expert that knows it, which makes the problem one of routing rather than of exchanging information.

Our experiments with divided inputs support this. When each expert was given a different part of the image, the other experts' messages raised the ensemble, and the gain disappeared when all three were given the same part. But every such ensemble stayed below the same experts given whole images, so dividing an input by hand tests the channel without making it useful. The gain from message dropout raises a different question. It was confirmed for vision transformers trained together from scratch, on one dataset, and it is about one point. Experts that we pre-trained separately and then trained on together gained about a tenth of that, so we do not yet know whether it can be had when combining models that already exist.

The settings where we expect communication to matter most are those in which each expert already holds a different part of the answer, for example experts that receive different modalities of an input, or that were trained on different sub-tasks. Experts like these are also likely to differ more in architecture and training than the ones we used, so their activation spaces will be further apart, and we think the next step is better ways of translating between those spaces, so that the channel can carry more of what one expert computed into another. Since only the encoder and decoder depend on the experts' architecture, we intend the same approach to apply to any set of experts, including pretrained language models.
