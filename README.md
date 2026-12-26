# Adversarial ML: Attacks and Defences on Image Classifiers

How easily can an image classifier be fooled, backdoored or stolen, and what can a defender do about it? This project implements **five attacks and two defences** from AI security research in PyTorch and tests them on CIFAR-10. All the attacked classifiers are VGG11-BN models.

- **Evasion**: fooling a model at test time (grey-box transfer attack, universal perturbation, adaptive attack on a randomised defence).
- **Backdoors**: hiding a trigger in a model, and recovering a working trigger as the defender (module backdoor, Neural Cleanse-style trigger reverse engineering).
- **Model and content protection**: evading a model fingerprinting scheme, and watermarking images.

**Tools:** Python, PyTorch, torchvision, NumPy, SciPy, CleverHans

## Results

| Area | Technique | Role | Setting | Result |
|---|---|---|---|---|
| Evasion | [Grey-box transfer attack](advml/attacks/greybox_transfer.py) | attack | targeted, L∞ ≤ 0.04, victim's outputs only, no gradients | **87%** targeted success |
| Evasion | [Universal adversarial perturbation](advml/attacks/uap.py) | attack | one perturbation shared by 100 images, L∞ ≤ 0.06 | **94%** classified as "cat" |
| Evasion | [EOT adaptive attack](advml/attacks/eot_adaptive.py) | attack | vs. random-crop majority-vote defence, L∞ ≤ 0.04 | **94%** targeted success (grey-box examples: 11%) |
| Backdoor | [Module backdoor](advml/backdoor/module_backdoor.py) | attack | 22K-param add-on module (0.08% of victim) | **95.3%** attack success, clean accuracy unchanged at 87.22% |
| Backdoor | [Trigger reverse engineering](advml/backdoor/trigger_reverse.py) | defence | no prior on trigger location, shape or colour | recovered trigger works on **99.3%** of images |
| Protection | [DeepJudge evasion](advml/ip_protection/deepjudge_evasion.py) | attack | no data, fingerprints unknown | detection evaded, accuracy 90.09% → 89.68% |
| Protection | [Deep watermarking](advml/ip_protection/watermark.py) | defence | fixed 16-bit message, all bits must match | **100%** TPR, **0%** FPR on 10,000 test images |

See [Limitations](#limitations) for how these numbers were measured.

## Key takeaways

- **Hiding the weights is not enough.** An attacker who knows the architecture and can query the model's outputs can train a close copy and craft adversarial examples that transfer to the original.
- **A defence has to be tested against an attacker who knows about it.** Random cropping cut ordinary adversarial examples from 87% to 11%, but an attack designed around the cropping got back to 94%. The defence also lowered the victim's clean accuracy from 87.22% to 41.68%.
- **Good clean accuracy does not mean a model is safe.** The backdoored model scores exactly the same on clean images as the original, so accuracy testing alone would not reveal the backdoor.
- **Fingerprints built from adversarial examples can be fragile.** A flip and a 1-pixel shift were enough to evade DeepJudge while costing 0.41 percentage points of accuracy.

## How each technique works

### 1. Grey-box transfer attack
Threat model: the attacker knows the victim's architecture and training recipe and can query its outputs, but can **never back-propagate through it**.

1. Train three VGG11-BN surrogates with different seeds.
2. Train a fourth "knock-off" surrogate by distilling the victim's soft labels at temperature 6 (about 90% agreement with the victim on the test set).
3. Warm-start with a high-confidence targeted Carlini-Wagner L2 attack [[1]](#references) on a weighted ensemble, where the knock-off gets 70% of the weight. Then project the result into the L∞ ball.
4. Refine with momentum PGD [[2]](#references) on rotating sub-ensembles. Input diversity [[3]](#references) (random resize and pad) and Gaussian-smoothed gradients [[4]](#references) improve transferability.
5. Query the victim (forward passes only) and keep the strongest candidate for each image.

![grey-box examples](assets/greybox_adversarial_examples.png)

*Adversarial images, labelled with the victim's (wrong) prediction.*

### 2. Universal adversarial perturbation
One `[3, 32, 32]` tensor [[5]](#references), added to every image, is optimised with Adam. The loss is targeted cross-entropy plus a margin hinge. Up to three random restarts are run and the best one is kept.

![UAP examples](assets/uap_examples.png)

*Different images with the same perturbation added, labelled with the victim's prediction.*

### 3. Adaptive attack against a randomised defence
The defence takes 21 random crops, each covering 20–50% of the image area, resizes them back to 32×32 and takes a majority vote. This is non-differentiable and stochastic, and it drops ordinary adversarial examples to 11% success. The attack uses **Expectation over Transformation** [[6]](#references): every PGD step averages the loss over 12 crops drawn from the defence's own distribution. Images that still resist get a higher loss weight, and candidates are scored over 105 fresh crops.

![random crop defence](assets/random_crop_defence.png)

*What the defence sees: original images (top row) and random crops of them.*

### 4. Module backdoor (TrojanNet-style)
Following the idea of TrojanNet [[7]](#references), the victim's weights stay untouched. A tiny CNN learns to output zeros on clean images and a strong "dog" logit when a 5×5 red square sits in the corner. Its logits are added to the victim's. After training, the module's mean clean logit is subtracted from its bias, so it stays neutral on clean images.

![clean vs triggered](assets/clean_vs_triggered.png)

*Top: clean images are classified normally. Bottom: images with the red square are all classified as "dog".*

### 5. Trigger reverse engineering (defence)
Here the defender has a backdoored model and clean training images, knows the suspected target label, and has to find out what triggers it. Following Neural Cleanse [[8]](#references), a full-image pattern and a soft mask are optimised so that `(1 − m)·x + m·p` is classified as the target label. The loss adds an L1 penalty on the mask and a total-variation term. The L1 cost adapts during training: it rises while the trigger still works and falls when it starts to fail, which shrinks the mask to a small patch.

The recovered patch is **not a pixel-perfect copy** of the real trigger. It contains the same red, but it has extra colours, a different shape, and sits on the left instead of in the bottom-right corner. The model was trained with random horizontal flips, so it also responds to triggers on the other side. For a defender this is still useful: a small patch that sends 99.3% of images to one class is strong evidence of a backdoor (the real trigger reaches 99.9%).

![reversed trigger](assets/reversed_trigger.png)

*Top: the real trigger, the recovered one, and the recovered one flipped. Middle and bottom: clean images, and the same images classified as "dog" once the recovered trigger is added.*

### 6. Data-free DeepJudge evasion
DeepJudge [[9]](#references) detects stolen models by testing them on secret adversarial "fingerprints". A copy is flagged when its behaviour on them is too close to the original's, measured by robustness distance (RobD) and Jensen-Shannon distance (JSD). A horizontal flip plus a 1-pixel reflect-padded shift barely affects natural images, but it breaks the brittle fingerprints:

| Metric | After the transform | Detection threshold |
|---|---:|---:|
| RobD | 0.599 | 0.388 |
| JSD | 0.354 | 0.226 |

Both values are above their thresholds, so the copy is no longer detected. The attack needs no data and no knowledge of the fingerprints.

### 7. Deep image watermarking
A perturbation generator and a bit decoder are trained jointly. The decoder learns to read a fixed 16-bit message from watermarked images and all zeros from clean ones. The distortion penalty ramps from 0.1 to 2.5 over training, so the watermark ends up barely visible while staying decodable.

![watermark examples](assets/watermark_examples.png)

*Clean images (top) and the same images with the watermark (bottom).*

## Limitations

- **Small test sets for the evasion attacks.** The grey-box attack and the UAP were measured on 100 test images and the EOT attack on 50, all of which the victim classified correctly before the attack.
- **The UAP was measured on the same 100 images it was optimised on**, and images that were already cats are not excluded. Its success on unseen images was not measured.
- **The watermark uses one fixed message.** Its robustness to JPEG compression, noise or cropping was not tested.
- **One dataset.** Everything was tested on CIFAR-10, so results may not carry over to larger images or models.

## Project layout

```
advml/
  common.py                 CIFAR-10 helpers, VGG11-BN, training recipe
  attacks/                  greybox_transfer, uap, eot_adaptive
  backdoor/                 module_backdoor, trigger_reverse
  ip_protection/            deepjudge_evasion, watermark
examples/                   end-to-end demos (train a victim, then attack it)
assets/                     result figures from the original runs
```

## Running

```bash
pip install -r requirements.txt
python -m examples.demo_evasion --attack all   # grey-box, UAP, EOT
python -m examples.demo_backdoor               # module backdoor + trigger recovery
python -m examples.demo_watermark              # watermark training + evaluation
```

CIFAR-10 downloads to `data/` automatically. Models and checkpoints go to `out/`. A GPU is strongly recommended: the grey-box attack alone trains four surrogate VGG11 models. DeepJudge evasion has no demo script, because it needs the original fingerprint set.

## Notes

- All results and figures come from the original notebooks, run on a Kaggle GPU. The code in this repo is a cleaned-up version of those notebooks and has not been re-run end to end.
- The original runs used pretrained models provided for the course: a VGG11-BN victim (87.22% accuracy) for the evasion attacks and the module backdoor, a backdoored VGG11-BN (86.58%) for trigger reverse engineering, and another VGG11-BN (90.09%) for DeepJudge. The demo scripts train their own models instead, so their numbers will differ.
- The original watermarking run used a convolutional autoencoder as the perturbation generator. The demo uses a smaller three-layer conv net.
- The CW L2 warm start uses [CleverHans](https://github.com/cleverhans-lab/cleverhans) (MIT licence).
- Developed as part of a university course on AI and cybersecurity. Everything here is for research and education on model robustness.

## References

1. Carlini and Wagner, [Towards Evaluating the Robustness of Neural Networks](https://arxiv.org/abs/1608.04644), 2016. (CW attack)
2. Dong et al., [Boosting Adversarial Attacks with Momentum](https://arxiv.org/abs/1710.06081), 2017.
3. Xie et al., [Improving Transferability of Adversarial Examples with Input Diversity](https://arxiv.org/abs/1803.06978), 2018.
4. Dong et al., [Evading Defenses to Transferable Adversarial Examples by Translation-Invariant Attacks](https://arxiv.org/abs/1904.02884), 2019.
5. Moosavi-Dezfooli et al., [Universal Adversarial Perturbations](https://arxiv.org/abs/1610.08401), 2016.
6. Athalye et al., [Synthesizing Robust Adversarial Examples](https://arxiv.org/abs/1707.07397), 2017. (Expectation over Transformation)
7. Tang et al., [An Embarrassingly Simple Approach for Trojan Attack in Deep Neural Networks](https://arxiv.org/abs/2006.08131), 2020. (TrojanNet)
8. Wang et al., [Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks](https://doi.org/10.1109/SP.2019.00031), IEEE S&P 2019.
9. Chen et al., [Copy, Right? A Testing Framework for Copyright Protection of Deep Learning Models](https://arxiv.org/abs/2112.05588), 2021. (DeepJudge)
