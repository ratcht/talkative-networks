# Results (draft notes, moved out of intro.md's Experiments section)



### Fashion-MNIST

- We first test the channel in a small, controlled setting. We train three small CNN experts on half of Fashion-MNIST, each with its own random class mix so that each expert favours different classes, and train the channel on a separate 40% of the data that no expert saw.
- Over 15 seeds, the channel reaches 90.4–90.8% accuracy, against 88.2% for bagging. When we match the number of trained parameters (about 55.7k), the channel reaches 90.4% and MoE routing 89.9%, and widening the MoE gate further does not close this gap.
- We also tested what happens when the experts start with no diversity at all. With three copies of the same expert, bagging is no better than a single expert (82.7%), but with a channel the copies reach 89.4%, which is higher than bagging three independently trained experts. Even three untrained, randomly initialized networks reach 87% once a channel is trained between them.

### Digits-Five

- Next, we test whether the channel can combine experts trained on different domains. We train three experts on MNIST, SVHN and USPS respectively, and evaluate the ensemble on MNIST-M, which none of the experts saw.
- We train the channel in two ways: on 8,700 labelled MNIST-M images, or on 8,700 images from the experts' own datasets only, so that no trained component ever sees MNIST-M.
- In this setting bagging (40.1%) performs worse than the best single expert (43.3%), and at least one expert is correct on only 63.2% of test images, which essentially bounds any method that combines the experts' outputs.
- When trained on MNIST-M, the channel reaches 75.8–80.6% over 5 seeds, well above both MoE routing (53.7%) and this bound. When trained only on the experts' own datasets, it still reaches 52.1–55.0%, 3.4–5.9 points above MoE routing trained on the same images.
- However, a single model with the same total number of parameters, trained on all the experts' data and then on the channel's data, still outperforms the channel. <TODO: numbers from the second digit run>

### PACS

- We then move to a larger domain shift. PACS contains the same 7 object classes in four styles: photos, art paintings, cartoons and sketches. We train each of three experts from scratch on one style, and evaluate the ensemble on the remaining style, holding out each style in turn.
- Before training a channel, we checked whether the experts hold complementary information, by training a classifier on all three experts' features and comparing it with one trained on the best single expert's features. We found no difference between the two.
- On each training style, the expert trained on that style is 5–27 points more accurate than bagging. This suggests the problem is closer to routing: for a given image, one expert knows the answer and the others do not.
- Over 5 seeds, the channel improves on bagging by about 3 points and on parameter-matched MoE routing by 2.3–3.1 points, although the two are level at the smallest channel size we tested. A single model trained on all the data performs about the same as the channel.
- Note that all methods remain close to the accuracy of always predicting the most common class, since experts trained from scratch on roughly a thousand images of one style transfer poorly to another.

### CIFAR-100

<TODO: from the teammate's report>

- Finally, we test the channel on larger experts that keep a residual stream of one shape throughout: three ResNets (12 blocks, 0.9M parameters) or three ViTs (12 blocks, 1.4M parameters).
- With frozen experts, the channel improves on bagging by 1.0–2.6 points on the ViT and by up to 1.2 points on the ResNet.
- We also trained the experts together with the channel from scratch. On the ViT, with dropout applied to the messages or to whole experts, the ensemble reaches 59.9–60.0%, against 58.8% for three experts trained separately and 55.0% for a single expert with the same total number of parameters. This result is preliminary, over 5 seeds.

