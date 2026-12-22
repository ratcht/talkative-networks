# Latent channels: ensembling frozen models through their activations

## tl;dr

We train small channels that frozen models can use to exchange activations and write into each other's intermediate layers before they answer. These latent channels outperform standard ensembling methods, and can produce correct outputs for inputs that every model in the ensemble gets wrong, which pure routing cannot. A control in which each model receives only its own message does just as well, however, so with frozen models the gain comes from the small trained module that the channel adds to each model, and not from the exchange. Receiving the other models' messages improved the ensemble in two settings: when each model was given a different part of the input, and when the models were trained together with the channel while the other models' messages were dropped at random. We aim to continue exploring better ways to translate between models whose activation spaces differ.

<Figure 1: diagram of the setup>

*Figure 1. A latent channel between three frozen models. Each model's encoder reads its activations at layer `l_r`, the channel mixes these messages across models with attention, and each model's decoder adds the message it receives into its activations at layer `l_w`. The models then finish their forward pass, and their predictions are averaged. Only the channel is trained. Here the write layer comes after the read layer; it can also come before it, in which case the layers in between are run again.*

## Introduction & Background:

<!-- The paragraphs up to "…has none to exchange." are the segment "Communication as an ensembling paradigm" (segments/communication-as-an-ensembling-paradigm-prose.md, copied 2026-12-21). The last two paragraphs carry what is kept from the earlier Introduction (git show 8b4ed64:blog/draft.md), reworked to build on the segment. Citation keys: refs.bib. -->

In ensembling we aim to build intelligent systems where individual models with complementary capabilities are combined in a way that produces better predictions as a collective than any one of them could alone. Classical ensembling is typically static: every member can be regarded in isolation during inference. Bagging [@breiman1996bagging], boosting [@freund1997decision] and mixtures of experts [@jacobs1991adaptive] all follow the combination rule

$$y = \sum_{i=1}^{N} w_i(x)\,h_i(x),$$

where each of the $N$ members $h_i$ is run independently on the input $x$ and their answers are combined through a set of weights that is, in general, input-dependent. Stacking [@wolpert1992stacked] can optionally be added to any of these approaches, after gating, to combine the members' predictions in less trivial ways through a learned function, $y = g(h_1(x), h_2(x), \ldots, h_N(x))$ [see @zhou2012ensemble, ch. 4]. In every case the members are computationally independent at inference: subject to the outcome of a gating network, where there is one, each expert can be run without regard to the others, and the results combined afterwards.

With the opening of the language frontier, a new mode of model ensembling emerged in the literature. In multi-agent debate [@du2024improving], several instances of a language model propose answers, read each other's, and revise over several rounds until they arrive at a common answer, an idea that goes back to blackboard systems, in which independent knowledge sources post and revise shared hypotheses [@erman1980hearsay]. ReConcile [@chen2024reconcile] seats different models at a round table and settles the discussion with a confidence-weighted vote, while Mixture-of-Agents [@wang2025mixture] arranges the models in layers, each agent taking all the outputs of the previous layer as auxiliary information for its own. Exchange-of-Thought [@yin2023exchange] draws four patterns of communication from network topology, and other work makes the connections between agents sparse [@li2024improving], dependent on the query [@liu2024dynamic], or themselves the object of optimisation [@zhuge2024language]. Notably, in this family of approaches members are no longer isolated during inference: models exchange information with their peers and adjust their approach accordingly.

Such an interaction turns a static prediction into a process that unfolds over several exchanges: each member consumes the shared input $x$ and the messages it receives, and then produces its vote and its own outgoing message. We can describe this dynamic system in the standard terms of a decision process with steps $t = 0, \ldots, T$. The state $s^{(t)}$ is the shared input together with every message sent so far. Member $i$ observes the part of the state it can hear, $o_i^{(t)}$: the input and the messages of the members $\mathcal{N}(i)$ it listens to, itself included. Its action $a_i^{(t)}$ pairs its vote $y_i^{(t)}$, its current answer in the answer space $\mathcal{Y}$, with its outgoing message $m_i^{(t)}$ in a message space $\mathcal{M}$, and the member itself is the policy $\pi_i$ from which the action is drawn. The transition simply adds the messages just sent to the state:

$$
\begin{aligned}
o_i^{(t)} &= \big(x,\ \{\, m_j^{(\tau)} : j \in \mathcal{N}(i),\ \tau < t \,\}\big), \\
a_i^{(t)} &= \big(y_i^{(t)},\, m_i^{(t)}\big) \sim \pi_i\big(\,\cdot \mid o_i^{(t)}\big), \\
s^{(t+1)} &= \big(s^{(t)},\, m_1^{(t)}, \ldots, m_N^{(t)}\big), \qquad s^{(0)} = x.
\end{aligned}
$$

At the horizon $t = T$, after $T$ exchanges, the final votes are combined as before, $y = \sum_i w_i(x)\, y_i^{(T)}$; with $T = 0$ no message is heard, and we are back at the classical ensemble. The task is still static; we have made answering it a more complicated, dynamic problem. Why would introducing such artificial dynamism be beneficial to an ensemble?

In such settings, it is possible to use the communication protocol itself as a separate direction for scaling the representational capacity of the group, in contrast to parameter count or the number of experts. Additional rounds allow each member to compute with what some other member has already worked out. The representational capacity of a network conditioned on $x$ alone is more limited than that of one whose computation is conditioned on the features of $x$ and the extra features of a message $m$: the former is simply the latter with a null message, and so can compute nothing that the latter cannot.

Scaling a group through its communication is a popular means of survival in nature, especially among eusocial insects. Some species that rely on stigmergy, coordination through traces left in the environment, use pheromonal signals simultaneously as a crude form of communication between their members and as a form of collective, shared memory [@theraulaz1999brief], and an ant colony choosing a nest site is less prone to cognitive overload than a lone ant facing the same choice [@sasaki2012groups]. In such a setting, no single agent needs to hold a complete representation of the task. The dynamics of the communication protocol between agents provide the ensemble with the computational tools necessary to find a solution.

This premise was also a central insight of the early cybernetic movement. The adaptive capabilities of a system depend not only on the capabilities of its constituents but also on the organization of information exchange between them. Wiener puts the point through the beehive: "How then does the beehive act in unison, and at that in a very variable, adapted, organized unison? Obviously, the secret is in the intercommunication of its members." [@wiener1961cybernetics, ch. VIII, p. 156]

If we were to accept such a premise, that communication can provide an alternative direction for the scaling of neural ensembles, it would be worth analysing the form communication takes in these newer LLM-based ensembles. In systems like multi-agent debate or Mixture-of-Agents, the members of the ensemble communicate with each other primarily through text. The use of natural language as the communication medium necessitates repeatedly decoding activations into text and encoding the text back into activations before a model can make use of the underlying information. It is natural to hypothesize that neuronal communication could be an improvement on this design. Such an exchange, of vectors in place of text, has already been tried between language models: CIPHER [@pham2024let] has debating models pass the expectation of their output embeddings in place of a sampled token, Communicating Activations [@ramesh2025communicating] combines one model's intermediate activation with another's part-way through its forward pass, and Cache-to-Cache [@fu2026cache] projects one model's key-value cache into another's, each reporting gains over communication in text. Learned messaging protocols are also an established part of multi-agent reinforcement learning [@foerster2016learning; @sukhbaatar2016learning; @das2019tarmac]. Text, moreover, is a medium that only language models possess: an ensemble of other networks, such as image classifiers, has none to exchange.

Here we test the premise that an ensemble can be scaled through communication, with image classifiers as its members and neuronal communication as the medium. In four image-classification settings, where we can train many ensembles cheaply and control exactly what each member knows, we freeze separately trained members and train a small latent channel between them (Figure 1). Between frozen members the exchange happens once, $T = 1$: the channel reads each member's message from its activations at one layer, mixes the messages across members, and adds what each member hears into its activations at another layer, before the final votes are averaged as in bagging.

The channel outperforms bagging in every setting, and can be right on inputs that every member gets wrong, where a weighted combination of the members' answers almost never is. To find out how much of this gain comes from the exchange itself, we retrain the same channels with each member listening only to itself, $\mathcal{N}(i) = \{i\}$: nothing then passes between members and the ensemble is static again, while each member keeps its trained encoder and decoder. With frozen members that are each given the whole image, this control does as well as the full channel in all four settings. The gain therefore comes from the small trained module that the channel adds to each member, and not from the communication between them. Hearing the others raises each member's own accuracy, but the members also come to agree more often, and the ensemble's accuracy barely moves. In other cases hearing the others does raise the ensemble above the control, among them when each member is given a different part of the image, none holding a complete representation of the input, and when three vision transformers are trained together from scratch, with the messages between them dropped at random during training.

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

The channel improved on bagging and on parameter-matched MoE routing in every setting where we compared them, but with frozen experts it mattered little which experts communicated with each other, as an expert that received only its own message performed about as well as one that received the others'. <TODO: check "in every setting where we compared them" against the Fashion-MNIST setting with experts that never saw each other's classes, where the gate is ahead by 26 points; that study is not reviewed yet. Moved here from the earlier Introduction, which no longer makes the claim.> Groups containing one much weaker expert were a partial exception: the weak expert gained from the other experts' messages, while the ensemble gained little. We think this reflects the tasks we chose rather than a limit of the channel, since in these settings every expert saw the full input, and our PACS experiments suggest that when experts are specialized by domain, each input has at most one expert that knows it, which makes the problem one of routing rather than of exchanging information.

Our experiments with divided inputs support this. When each expert was given a different part of the image, the other experts' messages raised the ensemble, and the gain disappeared when all three were given the same part. But every such ensemble stayed below the same experts given whole images, so dividing an input by hand tests the channel without making it useful. The gain from message dropout raises a different question. It was confirmed for vision transformers trained together from scratch, on one dataset, and it is about one point. Experts that we pre-trained separately and then trained on together gained about a tenth of that, so we do not yet know whether it can be had when combining models that already exist.

The settings where we expect communication to matter most are those in which each expert already holds a different part of the answer, for example experts that receive different modalities of an input, or that were trained on different sub-tasks. Experts like these are also likely to differ more in architecture and training than the ones we used, so their activation spaces will be further apart, and we think the next step is better ways of translating between those spaces, so that the channel can carry more of what one expert computed into another. Since only the encoder and decoder depend on the experts' architecture, we intend the same approach to apply to any set of experts, including pretrained language models.
