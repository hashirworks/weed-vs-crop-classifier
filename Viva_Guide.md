# Viva Guide — Weed vs Crop


## Say this first (30 seconds)

"Our model looks at a photo of one young plant and says CROP or WEED. We built a small CNN and compared it with EfficientNet-B0. We compared three optimizers, measured CPU against GPU, checked overfitting, and improved the best model with data augmentation. The final accuracy is 98.9% on photos the model never saw."


## Numbers to remember

- Images: 4,747. CROP 824 (17%), WEED 3,923 (83%).
- Split: 70% train, 15% validation, 15% test (3,322 / 712 / 713).
- Custom CNN: 91.7% test accuracy, 84.7% macro-F1, 390 thousand parameters.
- EfficientNet-B0 (Adam): 98.3% accuracy, 97.0% macro-F1, 4.0 million parameters.
- With augmentation (final): 98.9% accuracy, 98.0% macro-F1, only 8 mistakes.
- GPU was 18.1 times faster than CPU (1.9 s against 34.9 s for 20 steps).

## Data

- **Which dataset?** Kaggle Plant Seedlings Classification. It has 12 plant types.
- **How did you make 2 classes?** Maize, wheat and sugar beet are CROP. The other 9 are WEED.
- **Why 3 parts?** Train: the model learns. Validation: we choose the best epoch and model. Test: final exam, used only for reporting.
- **What is stratified split?** Every part has the same mix of plant types.
- **Is the data balanced?** No. Saying "WEED" every time already gives 82.8% accuracy. So we use macro-F1.
- **Preprocessing?** Resize to 224 x 224, scale pixels, normalise with ImageNet mean and std.

## CNN basics

- **Convolution:** a small filter (3 x 3) slides over the image and finds a pattern.
- **Feature map:** the result of one filter. It shows where the pattern is.
- **ReLU:** turns negative values into 0, so the network can learn curved (non-linear) things.
- **Max pooling:** keeps the biggest value in each 2 x 2 box, so the image gets half the size.
- **Receptive field:** the area of the photo that one neuron can "see". It grows in deeper layers.
- **Batch normalisation:** keeps numbers in a stable range, so training is easier.
- **Dropout:** switches off some values during training to reduce overfitting.
- **Global average pooling:** takes the average of each feature map, giving one number per filter.
- **Softmax:** turns the 2 scores into 2 probabilities that add to 1.
- **Cross-entropy loss:** big when the model is confident and wrong.

## Our two models

**Custom CNN:** 4 blocks (convolution, batch norm, ReLU, pooling) with 32, 64, 128, 256 filters, then average pooling, dropout and a linear layer. Trained from zero.

**EfficientNet-B0 (the modern one):**

- **Depthwise separable convolution:** filter each channel alone, then mix with 1 x 1 convolution. Much cheaper.
- **MBConv block:** make channels wide, filter, make narrow again, add the input (skip connection).
- **Squeeze-and-excitation:** learns which channels matter more.
- **Compound scaling:** grows depth, width and image size together.
- **Transfer learning:** we start with weights learned on ImageNet (about 1.2 million photos).
- **Which layers train?** Blocks 0–3 are frozen. Blocks 4–8 and the new 2-class layer train. Trainable: 3,944,380 of 4,010,110.
- **Why freeze early layers?** They find simple things (edges, colours) that are useful for any image.

## Training and optimizers

- **Epoch:** one pass over all training photos. We used 12. **Batch:** 32 photos per step.
- **Learning rate:** the size of each step.
- **SGD:** step against the gradient. Here it was smooth but slow (95% only at epoch 9).
- **SGD + momentum (0.9):** also remembers past directions, like a rolling ball. 95% at epoch 1.
- **Adam:** momentum plus a different step size for each weight. 95% at epoch 2, best validation score.
- **Why a smaller rate for Adam (0.0003)?** Adam's steps are already adjusted; a big rate would damage the pretrained weights.

## CPU vs GPU

- Same model, same batch size, same 20 steps on both.
- **Speedup** = CPU time / GPU time = 34.9 / 1.93 = 18.1.
- **Why is GPU faster?** It has thousands of small cores doing multiply-adds at the same time.
- **Proof of GPU use:** nvidia-smi was logged during training: about 85% use, 3.4 GB memory, process python3.

## Overfitting and evaluation

- **Overfitting:** training loss keeps falling but validation loss goes up. EfficientNet with Adam showed this after epoch 3 (0.051 to 0.106).
- **Underfitting:** the model cannot even learn the training data.
- **How did you control it?** We keep the best validation epoch, use dropout, and tried augmentation.
- **Confusion matrix of final model:** 588 weeds right, 2 weeds called crop, 6 crops called weed, 117 crops right.
- **Precision (CROP):** when it says CROP, how often true? 117 / (117 + 2) = 98.3%.
- **Recall (CROP):** of all real crops, how many found? 117 / (117 + 6) = 95.1%.
- **F1:** one number that balances precision and recall. **Macro-F1:** average of both classes.

## Our improvement

Data augmentation on training photos only: flips, rotation, random crop, small brightness changes. A plant seen from above has no "up", so these are realistic. Test mistakes went from 12 to 8, and the last validation loss from 0.106 to 0.044.

**Be honest:** on validation the gain is only 1 photo and we ran it once, so it is a small positive result, not a strong proof.


## Hard questions

- **Why is accuracy so high?** Clean photos with similar background, and pretrained weights. Also the same plant may appear on different days in train and test.
- **Will it work in a real field?** Not proven. It only saw tray photos with gravel.
- **What if I upload a cat?** It still says CROP or WEED. It has no "unknown" class.
- **Momentum had a better test score than Adam. Why not choose it?** We must choose with validation. Choosing with test would be cheating.
- **Custom CNN has fewer parameters. Why is it not cheaper?** It does 0.74 billion multiply-adds, EfficientNet 0.38 billion, because EfficientNet shrinks the image early and uses depthwise convolutions.
- **Which mistake is worse?** Calling a crop a weed, because the farmer may remove a good plant.

## Code map

| Where | What it does |
|---|---|
| `train.py → load_images, split_data` | read photos, remove copies, make the split |
| `augment, normalize` | image changes |
| CustomCNN, build_model | the two models, freezing |
| train_run | training loop, best epoch, test score |
| GpuLogger, device_comparison | GPU proof and CPU vs GPU time |
| `RUNS (bottom)` | the list of 5 experiments |
| `app.py` | the demo page |

**The training loop in 5 steps:** clear old gradients → model predicts → compute loss → backward() finds gradients → optimizer.step() changes weights.


## Showing the demo

1. Double-click run_demo.bat and wait for the page.
2. Pick a test photo: show a CROP and a WEED.
3. Change the model to Custom CNN and pick "Maize (abadd72ab)": it is wrong. Explain why the better model matters.
4. Upload a photo of your own and explain the limit.
Practise this once before the viva. The first start can take about a minute.

