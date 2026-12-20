# AI-Generated Image Detection Using Deep Learning
**CSC173 Deep Computer Vision Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Sheldon Ed T. Enario, 2023-1838  
**Semester:** AY 2025-2026 Sem 1  
[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.14%2B-orange)](https://pytorch.org) [![Streamlit](https://img.shields.io/badge/Streamlit-app-red)](https://streamlit.io)

## Abstract
Generative AI tools can now produce images that are very hard for people to tell apart from real photographs, which makes misinformation and fake content easier to spread. This project builds a deep learning classifier that labels an image as **REAL (human-made)** or **FAKE (AI-generated)** and demonstrates it in a local Streamlit web app. A small custom CNN was first trained on CIFAKE (32×32 images from one generator). It reached 95.92% on CIFAKE's own test set but did not generalize: it labelled a modern AI-generated image as REAL with 99.72% confidence. The project therefore moved to **OpenFake**, a dataset of high-resolution real images and images from many modern generators, and trained an ImageNet-pretrained **ResNet18** with transfer learning. Training only the final layer gave 64.60% test accuracy. In a controlled series of experiments, fine-tuning the last residual block (`layer4`) and increasing the training set from 2,000 to 3,000 images raised accuracy to **72.00%** on a held-out 500-image test set (macro F1 0.7167, ROC-AUC 0.7967), an improvement larger than the ±3.9-point margin of error. The final model is cautious: it catches about 61% of AI images while correctly keeping about 83% of real images, and it is weaker on compressed JPEGs (66.4%). The main contributions are an honest comparison showing why a high in-dataset score can be misleading, a reproducible improvement study, and a demo app that always presents results as estimates rather than proof.

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction
### Problem Statement
With modern generative AI tools (such as Stable Diffusion, Midjourney, DALL·E, and Gemini/Imagen), there is a vast and growing number of AI-generated pictures online today. Many of these images look very realistic and spread quickly on social media and messaging apps, where most people see them as compressed files with no information about where they came from. As a result, everyday users—including students, teachers, and general readers—cannot reliably tell whether an image is real or AI-generated. A simple tool that gives a **second opinion**, while being clear about its own uncertainty, can help people stop and check before they believe or share an image.

### Objectives
- Train a deep learning model that classifies an image as REAL (human-made) or FAKE (AI-generated).
- Show that a model trained on small, single-generator data (CIFAKE) does not transfer to real-world images, and fix this by training on a more realistic, multi-generator dataset (OpenFake).
- Improve the OpenFake model through controlled, one-change-at-a-time experiments and report whether each change is bigger than the margin of error.
- Build a simple local web app where anyone can upload an image and see the estimate, with clear warnings about accuracy and limitations.

![CIFAKE model failure on a real-world AI image](images/cifake_failure_example.png)  
*An AI-generated image (made with Gemini) that the CIFAKE-trained CNN labelled as REAL with 99.72% confidence. This failure is what motivated the switch to OpenFake.*

## Related Work
- **CIFAKE [1]:** Bird and Lotfi created CIFAKE, 60,000 real CIFAR-10 images and 60,000 matching images generated with Stable Diffusion v1.4, all at 32×32 pixels, and showed that a CNN can separate them with high accuracy. This project's first model reproduces that kind of result (95.92%), but the tiny resolution and single generator limit how well it transfers to real-world images.
- **OpenFake [2]:** Livernoche et al. released OpenFake, a large dataset of real images and high-quality images from many modern generators, aimed at realistic deepfake/AI-image detection. It is the main dataset for the final model.
- **Generalization of detectors [5][6][7]:** Wang et al. showed that a ResNet classifier trained on one GAN, with augmentation, can partly generalize to other GANs; Ojha et al. showed that detectors trained on one generator often fail on unseen ones; Corvi et al. showed that diffusion-model images are harder to detect and that compression hurts detection. These findings match what this project observed.
- **Transfer learning [3][4]:** ResNet [3] pretrained on ImageNet [4] is a standard, strong starting point when only a few thousand training images are available.
- **Gap addressed here:** a small, student-scale study that (1) measures directly how a CIFAKE-trained model fails on real-world images, (2) runs controlled experiments on a limited OpenFake subset with honest confidence intervals, and (3) packages the result in a transparent, local demo app that explains its limits.

## Methodology
### Dataset
**Stage 1: CIFAKE** (`dragonintelligence/CIFAKE-image-dataset` on Hugging Face)
- 100,000 training images and 20,000 test images, 32×32 pixels, classes FAKE / REAL.
- Split: the original training set was split 80/20 (stratified, seed 42) into **80,000 train / 20,000 validation**; the official **20,000 test** images were kept for the final evaluation.
- Preprocessing: convert to tensor and normalize each RGB channel with mean 0.5 and std 0.5.

![CIFAKE samples](images/cifake_samples.png)

**Stage 2: OpenFake** (`ComplexDataLab/OpenFake`, config `core`, revision `v2.0`, licence CC BY-NC 4.0)
- Loaded with Hugging Face **streaming**, so the full dataset did not have to be downloaded.
- A balanced subset was taken from the official splits in the dataset's own order:

| Split | FAKE | REAL | Total | Used for |
|-------|------|------|-------|----------|
| Train (first version, runs A and B) | 1,000 | 1,000 | 2,000 | Training |
| Train (larger version, runs C and D) | 1,500 | 1,500 | 3,000 | Training |
| Validation | 250 | 250 | 500 | Choosing the best epoch and the best run |
| Test | 250 | 250 | 500 | Final held-out evaluation only |

- Preprocessing: every image was converted to RGB, resized to **224×224** and saved as **JPEG (quality 90)**. During training, images were normalized with the **ImageNet mean and std** and randomly flipped horizontally. Validation and test images were never augmented.
- Class order everywhere: **FAKE = 0, REAL = 1**.

### Architecture
**Stage 1: custom CNN for CIFAKE (93,954 parameters)**
- 3 convolution blocks: Conv(3→32) → Conv(32→64) → Conv(64→128), each with BatchNorm and ReLU; max-pooling after the first two.
- Global average pooling → Dropout(0.4) → Linear(128→2).

**Stage 2: ResNet18 with transfer learning (final model)**
- Backbone: **ResNet18** pretrained on ImageNet (`ResNet18_Weights.DEFAULT`).
- Head: the final fully connected layer replaced with **Linear(512→2)**.
- Final model (run C): `conv1` to `layer3` are **frozen**; **`layer4` and the new head are trained** (8,394,754 trainable parameters out of 11,177,538).

```mermaid
flowchart LR
    A["Input image"] --> B["Resize 224x224, JPEG q90, ImageNet normalization"]
    B --> C["ResNet18 conv1 to layer3 (frozen, ImageNet weights)"]
    C --> D["layer4 (fine-tuned)"]
    D --> E["Global average pool"]
    E --> F["Linear 512 to 2"]
    F --> G["Softmax: P(FAKE), P(REAL)"]
```

**Hyperparameters**

| Parameter | CIFAKE CNN | OpenFake ResNet18 baseline (run A) | OpenFake ResNet18 final (run C) |
|-----------|-----------|-----------------------------------|---------------------------------|
| Input size | 32×32 | 224×224 | 224×224 |
| Batch size | 64 | 16 | 16 |
| Optimizer | AdamW | AdamW | AdamW |
| Learning rate | 0.001 | 0.001 (head only) | 0.001 (head), 0.0001 (`layer4`) |
| Weight decay | 0.0001 | 0.0001 | 0.0001 |
| Epochs | 50 | 10 | up to 10 (early stopping, patience 4) |
| Best checkpoint chosen by | lowest validation loss (epoch 35) | lowest validation loss (epoch 9) | highest validation accuracy (epoch 7) |
| Loss | Cross-entropy | Cross-entropy | Cross-entropy |
| Hardware | Google Colab, Tesla T4 GPU | Google Colab, CPU | Google Colab, CPU |

### Training Code Snippet
Excerpt from `AI_Image_Detection_Improving_Model.ipynb` (model setup used for runs B to D):

```python
def new_model(unfreeze):
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, 2)            # FAKE = 0, REAL = 1
    for p in m.parameters(): p.requires_grad = False  # freeze everything
    for name in unfreeze:                             # e.g. ["layer4"]
        for p in getattr(m, name).parameters(): p.requires_grad = True
    for p in m.fc.parameters(): p.requires_grad = True
    return m.to(device)

groups = [{"params": model.fc.parameters(), "lr": 1e-3}] + \
         [{"params": getattr(model, n).parameters(), "lr": 1e-4} for n in unfreeze]
optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
```

The app uses `detector.py`, which prepares an uploaded image exactly like the training images (resize to 224×224, re-save as JPEG quality 90, ImageNet normalization) and returns the label and the probability that the image is AI-generated.

## Experiments & Results
### Stage 1: CIFAKE CNN

| Metric (CIFAKE official test set, 20,000 images) | FAKE | REAL |
|---|---|---|
| Precision | 0.9538 | 0.9648 |
| Recall | 0.9652 | 0.9532 |
| F1-score | 0.9594 | 0.9590 |
| **Overall accuracy** | **95.92%** | |

![CIFAKE loss curve](images/cifake_loss_curve.png)
![CIFAKE confusion matrix](images/cifake_confusion_matrix.png)

Despite this high score, the model failed on a real-world AI image (see [Introduction](#introduction)): it predicted REAL with 99.72% confidence. The model had learned the features of 32×32 Stable Diffusion v1.4 images, not general signs of AI generation.

### Stage 2: OpenFake ResNet18 experiments
Each run changes **one thing** and is measured on the **same** validation and test images. The ± value is the 95% margin of error for test accuracy with 500 test images.

| Run | What changed | Train images | Val acc | Test acc (± 95%) | Test F1 | Test ROC-AUC | Compressed test acc |
|-----|--------------|--------------|---------|------------------|---------|--------------|---------------------|
| A | Baseline: only the final layer trained | 2,000 | 67.20% | 64.60% (± 4.2) | 0.6454 | 0.6930 | 60.40% |
| B | A + fine-tune last block (`layer4`) | 2,000 | 75.40% | 67.60% (± 4.1) | 0.6722 | 0.7217 | 62.40% |
| **C** | **B + more training images** | **3,000** | **79.00%** | **72.00% (± 3.9)** | **0.7167** | **0.7967** | **66.40%** |
| D | C + augmentation (random crop, flip, JPEG) | 3,000 | 74.20% | 67.20% (± 4.1) | 0.6711 | 0.7307 | 64.00% |

*Compressed test = the same test images re-saved as JPEG quality 70, to simulate images shared online.*

Compared with baseline A:
- **Run B:** +3.0 points, better but within the margin of error.
- **Run C:** +7.4 points, **clearly better** (larger than the margin of error). Selected as the final model because it had the highest **validation** accuracy.
- **Run D:** +2.6 points, within the margin of error; the augmentation did not help in this setting.

![Experiment comparison](images/experiment_comparison.png)

**Final model (run C) on the 500-image test set**

![Final confusion matrix](images/openfake_final_confusion_matrix_test.png)

| | Predicted FAKE | Predicted REAL |
|---|---|---|
| **True FAKE (250)** | 153 | 97 |
| **True REAL (250)** | 43 | 207 |

- Recall for AI images: 153 / 250 = **61.2%** (it catches about 6 in 10 AI images).
- Recall for real images: 207 / 250 = **82.8%** (it rarely calls a real image AI).
- Precision when it says FAKE: 153 / 196 = **78.1%**.

Baseline (run A) training curves:

![OpenFake baseline loss curve](images/openfake_baseline_loss_curve.png)
![OpenFake baseline accuracy curve](images/openfake_baseline_accuracy_curve.png)

### Demo
The model is demonstrated in a local **Streamlit** web app (`app.py`, styles in `style.css`). The user uploads a JPG, PNG or WEBP image and the app shows:
- an image preview and the predicted label (FAKE (AI) or REAL (HUMAN));
- the probability that the image is AI-generated and the probability that it is human-made, with bars;
- an **UNCERTAIN (leaning …)** badge when the AI probability is between 40% and 60%;
- a notice that the result is **an estimate, not proof**, and that the model is about **72% accurate** on its test set;
- a sidebar with **Limitations** (screenshots, heavy compression, photos of screens or prints, subtle AI edits of real faces, and unseen AI tools can be misclassified);
- "Analyze another image" and "Reset" buttons.

Everything runs locally: images are not saved and are never sent to any external service.

## Discussion
- **Strengths:**
  - The final model is clearly better than the baseline (+7.4 points, outside the margin of error) and has a ROC-AUC of about 0.80, so its scores rank AI images above real ones most of the time.
  - It is **cautious**: when it says FAKE it is right about 78% of the time, and it keeps about 83% of real images as REAL, which lowers the risk of wrongly accusing a real photo.
  - The pipeline is reproducible: the same validation and test images were used for every run, and `detector.py` prepares app images exactly like the training images.
- **Limitations:**
  - 72% accuracy is moderate; about 4 in 10 AI images are missed. Results must be treated as estimates.
  - Accuracy drops on compressed images (66.4%), which matters because most images online are compressed.
  - Small data: only 3,000 training images and 500 test images out of a much larger dataset, taken in the dataset's own order, so the mix of AI generators is unknown. Each run was trained once (no repeated seeds).
  - Screenshots, photos of screens or prints, subtle AI edits of real faces, and images from AI tools not in the training data are likely to be misclassified.
  - Training was done on CPU in Colab, which limited the number of images and epochs.
- **Insights:**
  - **A high score on an easy dataset can be misleading.** The CIFAKE CNN scored 95.92% but failed on a real-world image; the more realistic OpenFake task is much harder (64.6% to 72%).
  - **More data helped more than anything else.** Adding 1,000 training images (run C) gave the only improvement larger than the margin of error.
  - Fine-tuning `layer4` let the model learn quickly but it began to overfit (training accuracy about 97% vs validation about 75 to 79%), which is another sign that more data is needed.
  - The augmentation in run D did not help here, possibly because early stopping ended training after 5 epochs, before the model could benefit from harder training images.

## Ethical Considerations
- **False accusations:** a wrong FAKE label could harm a person whose real photo is called AI-generated. The model was chosen and presented to be cautious, and the app always says the result is an estimate, shows an UNCERTAIN state, and states the ~72% accuracy.
- **False reassurance:** a wrong REAL label could make a fake image seem trustworthy. The app's limitations section warns about the cases where this is most likely.
- **Bias:** the training subset covers only some generators and image types; images from unseen AI tools, or from cameras and content types not well represented, may be misclassified more often.
- **Privacy:** the app runs entirely on the user's computer; uploaded images are not stored and are not sent to any server.
- **Dataset licence:** OpenFake is licensed CC BY-NC 4.0, so this project and model are for non-commercial, educational use.
- **Misuse:** the model must not be used as the only evidence in decisions about people (for example in school discipline, journalism or legal matters), and the detector's feedback could be misused to tune fake images until they pass.

## Conclusion
This project showed that an AI-image detector that looks excellent on a simple dataset (CIFAKE, 95.92%) can fail completely on real-world images, and that a more realistic dataset gives a harder but more honest picture. Using an ImageNet-pretrained ResNet18 on OpenFake, fine-tuning the last residual block and training on more images raised held-out test accuracy from 64.60% to **72.00%** (F1 0.7167, ROC-AUC 0.7967). The model is wrapped in a local Streamlit app that presents its output as an estimate with clear limitations.

Future directions:
1. **More and more varied training data:** use many more OpenFake images, sampled across all generators, and train on a GPU with repeated runs to measure variance.
2. **Robustness to real-world files:** retrain the augmentation run (D) for longer and add more compression, resizing and screenshot-like examples to improve accuracy on compressed images.
3. **Stronger models and explanations:** try larger backbones or CLIP-based features, which are known to generalize better across generators, and add visual explanations (e.g. Grad-CAM) to show which image regions influenced the prediction.

## Installation
Tested on Windows with Python 3.13.

1. Get the project files: `git clone [your repository URL]` (or download the project folder).
2. Create and activate a virtual environment, then install the dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Make sure the trained weights `best_openfake_resnet18_final.pth` (about 43 MB) are in the same folder as `app.py`.
4. Start the app:
   ```powershell
   streamlit run app.py
   ```
   Then open the address shown in the terminal (usually http://localhost:8501).

> Do not start the app with `python app.py`; Streamlit apps must be started with `streamlit run`.

**requirements.txt:**
```
streamlit
torch
torchvision
pillow
```
The training notebooks were run in Google Colab and also use `datasets`, `scikit-learn`, `matplotlib`, `pandas` and `tqdm`.

**Project files**

| File | Purpose |
|------|---------|
| `detector.py` | Loads the model and prepares images exactly as in training; `predict()` returns the label and P(FAKE) |
| `best_openfake_resnet18_final.pth` | Final trained weights (run C) |
| `app.py` | Streamlit demo app |
| `style.css` | Layout and colors for the app |
| `images/` | Charts and figures used in this README (exported from the notebooks) |

## Notebooks

The Jupyter notebooks are too large to upload to GitHub, so they are hosted on Google Drive:

[Notebooks (Google Drive)](https://drive.google.com/drive/folders/1UA8tP6cxwYTmURInIe6uzAq0FOfmIkPp?usp=sharing)

| Notebook | Purpose |
|---|---|
| `AI_Image_Detection_CifakeOnly.ipynb` | CIFAKE data prep, CNN training and evaluation |
| `AI_Image_Detection_only_OpenFakeDataset.ipynb` | OpenFake subset, ResNet18 baseline (Run A) |
| `AI_Image_Detection_Improving_Model.ipynb` | Experiments B, C and D, final model |

[Watch the demo video](https://youtu.be/6FMypsvk--8)

[Watch the presentation video](https://youtu.be/IhOqH_9abj0)

## References
[1] Bird, J. J., and Lotfi, A. "CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images," *IEEE Access*, vol. 12, 2024.  
[2] Livernoche, V., Arodi, A., Musulan, A., Yang, Z., Salvail, A., Marceau Caron, G., Godbout, J.-F., and Rabbany, R. "OpenFake: An Open Dataset and Platform Toward Large-Scale Deepfake Detection," arXiv:2509.09495, 2025.  
[3] He, K., Zhang, X., Ren, S., and Sun, J. "Deep Residual Learning for Image Recognition," *CVPR*, 2016.  
[4] Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., and Fei-Fei, L. "ImageNet: A Large-Scale Hierarchical Image Database," *CVPR*, 2009.  
[5] Wang, S.-Y., Wang, O., Zhang, R., Owens, A., and Efros, A. A. "CNN-Generated Images Are Surprisingly Easy to Spot... for Now," *CVPR*, 2020.  
[6] Ojha, U., Li, Y., and Lee, Y. J. "Towards Universal Fake Image Detectors that Generalize Across Generative Models," *CVPR*, 2023.  
[7] Corvi, R., Cozzolino, D., Zingarini, G., Poggi, G., Nagano, K., and Verdoliva, L. "On the Detection of Synthetic Images Generated by Diffusion Models," *ICASSP*, 2023.  
[8] Paszke, A., et al. "PyTorch: An Imperative Style, High-Performance Deep Learning Library," *NeurIPS*, 2019.

## GitHub Pages
View this project site: [https://jjmmontemayor.github.io/csc173-1s-2026/final-project/](https://jjmmontemayor.github.io/csc173-1s-2026/final-project/)
