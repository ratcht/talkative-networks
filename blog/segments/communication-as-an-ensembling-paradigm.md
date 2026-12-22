# Communication as an ensembling paradigm

Working notes for one segment of the blog post. Nested bullets only: no prose
until the flow is settled.

- Cite with `[@key]`, where `key` is an entry in `../refs.bib`.
- Mark a claim that still needs a number or a source with `(?)`.
- Existing text on the same ground: `../draft.md` (Introduction, first three
  paragraphs) and `../outline.md` (section 2, Motivation).
- the use of quotation mark `""` indicates written prose not a direct quote 
- `[Note]` denotes a comment by the writer not to be read as part of the flow or plan
- `[Quote]` marks a direct quotation from a source, word for word, with the page where known
- `[Review]` marks a comment added in review (Claude), not part of the flow; delete once dealt with
## Goal

What the reader should believe, or be able to do, after this segment.

- Communicate the underlying premise of the research, why communication could be beneficial in an ensmebling setting, precedents, etc in an interesting and engaging manner

## Flow

One top-level bullet per step of the argument, in reading order. Under each
step, nest what supports it: the reason, the evidence, the source.

- "In ensembling we aim to build intelligent systems where individual models with complementary capabilities are combined in a way that produces better predictions as a collective than any one of them could alone."

- Classical ensembling is typically static: every member can be regarded in isolation during inference
  - Bagging [@breiman1996bagging], Boosting [@freund1997decision], and MoEs [@jacobs1991adaptive] all follow the combination rule $y = \sum_i w_i(x)h_i(x)$ where every member $h_i$ is run independently and their answers are combined through a (input-dependent in general) set of weights
  - Stacking [@wolpert1992stacked] can optionally be combined with any of these approaches (after gating) by combining model predictions in less trivial ways $y = g(h_1(x), h_2(x),\ldots, h_N(x))$ with a learned $g$
  - At inference every member of the ensemble is computationally independent
    - Subject to an outcome of the gating network, all experts can be run independent of the outcome of the others and their results combined afterwards
  - These combination rules in one place: [@zhou2012ensemble], chapter 4

- "With the opening of the language frontier, a new mode of model ensembling emerged in the literature."
  - Multi-Agent Debate [@du2024improving], others
    - the models propose answers, read each other's, and revise over several rounds
  - Notably, in this family of approaches members are no longer isolated during inference, models exchange information with their peers and adjust their approach accordingly
  - independent knowledge sources that post and revise shared hypotheses go back to blackboard systems [@erman1980hearsay], and learned messages between networks to multi-agent RL (last step)

- Such an interaction turns a static prediction into a process that unfolds over several exchanges
  - each member consumes a the shared input $x$ and the messages it receives. It then produces its vote and its own outgoing message
  - In such  a dynamic system we have: 
    - State $s^{(t)}$: the shared input $x$ and every message sent so far
    - Observation $o_i^{(t)}$: what member $i$ sees of the state, $x$ and the messages it hears
    - Action $a_i^{(t)}$: its vote and its outgoing message
    - Policy $\pi_i$: the member itself, mapping its observation to its action
    - Transition: the messages just sent are added to the state
    - Horizon: $T$ exchanges, then the final votes are combined as above. $T = 0$ is the classical ensemble
  - The task is still static; we have made answering it a more complicated, dynamic problem

- Why would introducing such artificial dynamism be beneficial to an ensemble?

- In such settings, it is possible to use the communication protocol itself as a separate direction for scaling the representational capacity of the group in contrast to parameter count or the number of experts
  - Additional rounds allow each member to compute something some other member has already worked out.
    - The representational capacity of a network which is conditioned on $x$ alone is more limited than one whose computation is conditioned on the features of $x$ and the extra features of $m$. 
      - Note that the network with no message conditioning would simply be the network with message conditioning with null message
  - This phenomenon is a popular means of survival in nature, especially among eusocial insects
    - some species which utilise stigmergy use pheromonal signals simultaneously as both a crude form of communication between their members and a form of collective, shared memory between agents [@theraulaz1999brief]
    - an ant colony choosing a nest site is less prone to cognitive overload than a lone ant facing the same choice [@sasaki2012groups]
    - "In such a setting, no single agent needs to hold a complete representation of the task. The dynamics of the communication protocol between agents provide the ensemble with the computational tools necessary to find a solution."

- This premise was also a central insight of the early cybernetic movement. "The adaptive capabilities of a system depend not only on the capabilities of its constituents but also on the organization of information exchange between them."
  - Wiener, "Cybernetics", Chapter VIII [@wiener1961cybernetics]
  - [Quote] "How then does the beehive act in unison, and at that in a very variable, adapted, organized unison? Obviously, the secret is in the intercommunication of its members." (p. 156)

- If we were to accept such a premise, that communication can provide an alternative direction for the scaling of neural ensembles, it would be natural to analyse the form communication takes in these newer LLM-based ensembles
  - In systems like Multi-Agent Debate or Mixture of Agents, different members of the ensemble communicate with each other primarily through the use of text
  - The use of natural language, as the communication medium, necessitates the repeated encoding and decoding of the text in order to produce the activations needed for the model to make use of the underlying information
  - "It is natural to hypothesize that neuronal communication could be an improvement on this design."
    - Already tried between LLMs: vectors in place of text, with reported gains [@pham2024let; @ramesh2025communicating; @fu2026cache]
    - Learned, text-free messages are established in multi-agent RL [@foerster2016learning; @sukhbaatar2016learning; @das2019tarmac]
    - Only language models have text; image classifiers have none

## High Level Flow Plan 

- classical ensembling is unidirectional, and static, every expert can be regarded in isolation during inference 
- when LLMs became a popular research topic alot of focus was put in a specific class of ensembles in which language models can exchange messages/information during the computation
- These communicative/dynamic ensembles can represent a new frontier for ensemble learning 
- Communication can be regarded as an orthogonal direction (in comparison to model size/representational capacity) for scaling  intelligence 
  - We observe this already in nature 
    - Social insects which engage in stigmergy use pheremonal signals as both a crude source of communication, and a form of dynamic memory 
      - In this context (nest finding, path selection, etc) no one member needs to consider the entire representation of the optimisation problem, that lives in the dynamics of the communication between the agents
  - This was known to us in the past 
    - A central theme in early cybernetics writing esp through weiner was that the way societies organize their communication structures directly can determine their their capabilities
  - This is known to us again through modern works in LLM swarms Multi-agent debate, Mixture of Agents, etc
- If we were to accept this premise it would only be natural to ask what the role of this view would be in ensemble learning 
- Communication in these LLM-based ensembles, are primarily through text 
  - This means that the text has to be repeatedly encoded and decoded before it reaches a network 
  - Neuronal communication then seems like an immediate improvement on this design 

## Not placed yet

Ideas that may belong in this segment but have no place in the flow so far.

- [Note] wouldnt be bad to fact check the sources below further
- O'Donnell et al. 2015, "Distributed cognition and social brains: reductions in mushroom body investment accompanied the origins of sociality in wasps", Proceedings of the Royal Society B [@odonnell2015distributed]
  - Formulate the "Distirbuted Cognition Hypothesis", social communication instead of individual cognition can incentivise reduced brain investment in social species.
- Sasaki & Pratt 2012, "Groups have a larger cognitive capacity than individuals", Current Biology [@sasaki2012groups] (placed)
  - Experimentally demonstrate that ant colonies choosing nest sites, are less susiptible to cognitive overload than isolated ants performing the same task 
- Feinerman & Korman 2017, "Individual versus collective cognition in social insects", Journal of Experimental Biology [@feinerman2017individual]
  - explicitly draw a connection between ANNs and group cognition 
    - [Review] checked: the review contrasts computation in brains with insect colonies; it does not discuss ANNs
  - Good review article 
- Parked from the review, one line each (what each source does and does not support is in the comments of `../refs.bib`)
  - Evidence on debate is mixed once voting is the baseline [@huang2024large; @choi2025debate; @smit2024should]
  - Limits of the insect analogy: lone ants beat colonies on an easy choice [@sasaki2013ant]; members given the same input do not split the work automatically
  - Objections the claim will meet: with the same input it is one larger network with unusual wiring; computing more is not getting more right
  - Toy for the claim: three shapes, label = an odd number present. Two one-plane members fail under any combiner of their answers and succeed with one message
  - Standard name of the dynamic system: a degenerate Dec-POMDP with communication (?)
  - Passing vectors needs common ground that text does not: a shared vocabulary, aligned spaces, or a trained projector
  - A fixed protocol (TCP/IP; debate in text) adds no weights; a learned one does

## Flow before the 2026-12-21 revision

The flow as it stood before this revision, for comparison. Delete when no longer needed.

- "In ensembling we aim to build intelligent systems where individual models with complementary capabilities are combined in a way that produces better predictions as a collective than any one of them could alone."

- Classical Ensembling is typically compositional. Where information flows in a single direction 
  - Bagging, Boosting, and MoEs all follow the combination rule $y = \sum_i w_i(x)h_i(x)$ where every member $h_i$ is run independently and their answers are combined through a (input-dependent in general) set of weights
  - Stacking can optionally be combined with any of these approaches (after gating) by combining model predictions in less trivial ways $y = g(h_1(x), h_2(x),\ldots, h_m(x)$ with a learned $g$.
  - At inference every member of the ensemble is computationally independent
    - Subject to an outcome of the gating network, all experts can be run independent of the outcome of the others and their results combined afterwards

- "With the opening of the language frontier, a new mode of model ensembling emerged in the literature."
  - Multi-Agent Debate [@du2024improving], Mixture of Agents [@wang2025mixture], others 
  - Notably, in this family of approaches information flow during inference is not unidirectional, models exchange information with their peers and adjust their approach accordingly 

- Such an interaction model can be modeled as a degenerate MDP 
  - where the observation space consists of the shared observation (problem statement) of the ensemble augmented by the messages received by other ensemble members  $\mathcal S = \{(s_{\text{shared}}, s_{\text{msg}})| s_{\text{shared}} \in X, s_{\text{msg}} \in \mathcal M\}$
  - the action space can be thought of as the expert's vote augmented by its outgoing message(s) $\mathcal A = \{(a_\text{vote}, a_{\text{msg}})| a_{\text vote} \in \mathcal O_{ensemble}, a_{\text{msg}} \in \mathcal M  \}$
  - the transition dynamics of the system then is simply how the other agents in the system react to outgoing messages until a truncation signal finsihes deliberation and returns the ensmble's answer
- Why would introducing such artificial dynamism be beneficial to an ensemble? 

[Note] The break from top to bottom here is slightly awkward. 

- In such settings, it is possible to use the communication protocol itself as an orthogonal vector for scaling the representational capacity of the group in contrast to parameter count or the number of experts
  - This phenomenon is a popular means of survival in nature, especially among eusocial insects 
  - some species which utilise stigmergy use pheremonal signals simultaneously as both a crude form of communication between their members and a form of collective, shared memory between agents 
    - Theraulaz & Bonabeau 1999, "A Brief History of Stigmergy" [@theraulaz1999brief]
  - "In such a setting, no single agent needs to hold a complete representation of the task. The dynamics of the communication protocol between agents provide the ensemble with the computational tools necessary to find a solution."
- This premise was also a central insight of the early cybernetic movement. "The adaptive capabilities of a system depend not only on the capabilities of its constituents but also on the organization of information exchange between them." 
  - Wiener, "Cybernetics", Chapter VIII [@wiener1961cybernetics]

- If we were to accept such a premise, that communication can provide an alternative direction for the scaling of neural ensembles, it would be natural to analyse the form communication takes in these newer LLM-based ensembles
  - In systems like Multi-Agent Debate or Mixture of Agents, different members of the ensemble communicate with each other primarily through the use of text 
  - The use of natural language, as the communciation medium, necesitates the repeated encoding and decoding of the text in order to produce the activations needed for the model to make use of the underlying information 
    - Sources that make this argument for LLMs and try the alternative (added on request; figures are from each abstract, the catch from each paper's limitations)
      - CIPHER [@pham2024let]: debating LLMs skip the token sampling step and pass the expectation of the output embeddings instead; 0.5-5.0% over text debate with no change to the weights. Catch: the models must share a vocabulary
      - Communicating Activations [@ramesh2025communicating]: pause model B at a middle layer, combine its activation with model A's, continue the forward pass; up to 27.0% over text with under a quarter of the compute and no new parameters. Catch: the two models need aligned embedding spaces
      - Cache-to-Cache [@fu2026cache]: a trained network projects one model's KV-cache into another's; about 3.1-5.4% over text communication and 2.5x faster. Catch: the projection has to be trained
  - "It is natural to hypothesize that neuronal communication could be an improvement on this design."
