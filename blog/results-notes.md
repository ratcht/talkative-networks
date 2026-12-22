# Results (draft notes, moved out of intro.md's Experiments section)



### Fashion-MNIST

- We first test the channel in a small, controlled setting. We train three small CNN experts on half of Fashion-MNIST, each with its own random class mix so that each expert favours different classes, and train the channel on a separate 40% of the data that no expert saw.
- Over 15 seeds, the channel reaches 90.4–90.8% accuracy, against 88.2% for bagging. When we match the number of trained parameters (about 55.7k), the channel reaches 90.4% and MoE routing 89.9%, and widening the MoE gate further does not close this gap.
- The control in which each expert receives only its own message does as well as the channels in which experts communicate: with the write layer after the read layer, 90.4% against 90.4% (average of all messages) and 90.4% (attention), and with the write layer before it, 90.7% against 90.8% and 90.6%.
- Receiving the average of all messages raises each expert's own accuracy (88.2% to 88.9%) but also how often the experts agree (88.0% to 90.3%), and the ensemble stays at 90.4%.
- We also tested what happens when the experts start with no diversity at all. With three copies of the same expert, bagging is no better than a single expert (82.7%), but with a channel in which each copy receives only its own message the copies reach 89.4%, which is higher than bagging three independently trained experts. Even three untrained, randomly initialized networks reach 87% once such a channel is trained into them.

### Digits-Five

- Next, we test whether the channel can combine experts trained on different domains. We train three experts on MNIST, SVHN and USPS respectively, and evaluate the ensemble on MNIST-M, which none of the experts saw.
- We train the channel in two ways: on 8,700 labelled MNIST-M images, or on 8,700 images from the experts' own datasets only, so that no trained component ever sees MNIST-M.
- In this setting bagging (40.1%) performs worse than the best single expert (43.3%), and at least one expert is correct on only 63.2% of test images, which essentially bounds any method that combines the experts' outputs.
- When trained on MNIST-M, the channel reaches 75.8–80.6% over 5 seeds, well above both MoE routing (53.7%) and this bound. When trained only on the experts' own datasets, it still reaches 52.1–55.0%, 3.4–5.9 points above MoE routing trained on the same images.
- The control in which each expert receives only its own message is as good as or better than every channel in which experts communicate. Trained on MNIST-M it reaches 80.6%, the highest value above, and the channels that communicate are on average 1.0 ± 0.2 points below it. Trained on the experts' own datasets, they are 0.1 ± 0.2 below it.
- However, a single model with the same total number of parameters, trained on all the experts' data and then on the channel's data, still outperforms the channel. <TODO: numbers from the second digit run>

### PACS

- We then move to a larger domain shift. PACS contains the same 7 object classes in four styles: photos, art paintings, cartoons and sketches. We train each of three experts from scratch on one style, and evaluate the ensemble on the remaining style, holding out each style in turn.
- Before training a channel, we checked whether the experts hold complementary information, by training a classifier on all three experts' features and comparing it with one trained on the best single expert's features. We found no difference between the two.
- On each training style, the expert trained on that style is 5–27 points more accurate than bagging. This suggests the problem is closer to routing: for a given image, one expert knows the answer and the others do not.
- Over 5 seeds, the channel improves on bagging by about 3 points and on parameter-matched MoE routing by 2.3–3.1 points, although the two are level at the smallest channel size we tested. A single model trained on all the data performs about the same as the channel.
- The control in which each expert receives only its own message gains as much over bagging as the channels in which experts communicate: 3.1 points, against 2.9 (attention) and 3.4 (average of all messages).
- Note that all methods remain close to the accuracy of always predicting the most common class, since experts trained from scratch on roughly a thousand images of one style transfer poorly to another.

### CIFAR-100

Numbers from the reports under `docs/reports/`; `outline.md` names the report beside each.

- Finally, we test the channel on larger experts that keep a residual stream of one shape throughout: three ResNets (12 blocks, 0.9M parameters) or three ViTs (12 blocks, 1.4M parameters).
- With frozen experts, the channel improves on bagging by 1.0–2.6 points on the ViT and by up to 1.2 points on the ResNet, over 5 seeds. These are the values of the control in which each expert receives only its own message. Over 34 comparisons, every channel in which experts communicate is between 0.53 points below the control and 0.20 above it.
- We also trained the experts together with the channel from scratch. When each expert simply receives the average of all three streams, the ensemble is worse than the control, by 3.0 points on the ResNet and 0.5 on the ViT, over 5 seeds. Each expert becomes more accurate on its own (by 1.1 and 2.8 points), but the experts agree far more often, and on the ResNet averaging them adds 0.7 points where it added 4.8.
- With message dropout, where each other expert's stream is left out of the average with probability 0.3 during training, the ViT ensemble reaches 60.1%, against 58.9% for the control and 58.8% for three experts trained separately. It is ahead of both on 10 of 10 seeds that were not used to choose the design.
- With experts a third of the size it reaches 59.2%, against 57.9% and 58.0%, again on 10 of 10 seeds. A single expert with about that number of parameters reaches 52.7%, and a single wider expert with 3.75M parameters reaches 55.0%.
- When the other experts' streams are withheld at evaluation, the full-size ensemble falls from 59.7% to 58.1% on validation, below the control (58.8%).
- On the ResNet, no ensemble in which experts communicate is ahead of the control.
- Finally, we gave each expert a different part of the image. With frozen experts that each receive their own crop, attention between experts adds 6.2 points to the ViT ensemble and 2.3 to the ResNet ensemble over the control. When all three receive the same crop, it adds −0.25 and +0.25.
- With the image's patches dealt among three ViTs trained together, attention adds 1.35 points on 5 of 5 seeds. Every ensemble with divided inputs is below the same experts given whole images, the best by 3.0 points.

