# CSC173 Deep Computer Vision Project Progress Report
**Student:** Sheldon Ed T. Enario, 2023-1838  
**Date:** December 13, 2026  
**Repository:** [https://github.com/CodeDotcom2/student-csc173-repository](https://github.com/CodeDotcom2/student-csc173-repository)  
 
 
## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation (CIFAKE) | ✅ Completed | 120,000 images downloaded and preprocessed |
| Initial Training and Baseline Evaluation | ✅ Completed | CIFAKE CNN trained for 50 epochs; 95.92% accuracy on the official test set |
| Real-World Image Testing | ✅ Completed | The CIFAKE model did not generalize to real-world images (an AI-generated image was classified as REAL with 99.72% confidence) |
| Dataset Revision (OpenFake) | ✅ Completed | Based on the real-world test results, the OpenFake dataset was adopted because it contains high-quality, real-world style images; a balanced 3,000-image subset was prepared |
| OpenFake Training and Evaluation | ✅ Completed | ResNet18 transfer learning (10 epochs); 64.60% accuracy on the OpenFake test set |
| Model Fine-tuning | 🔄 In progress | Improving the OpenFake model for real-world images |
| Web Application (Streamlit) | ⏳ Not Started | Planned after the final model is selected |
 
## 1. Dataset Progress
- **Total images:** CIFAKE 120,000 (32 × 32 pixels); OpenFake subset 3,000 (1024 × 1024 originals)
- **Train/Val/Test split:**
  - CIFAKE: 66.67%/16.67%/16.67% (80,000/20,000/20,000). The official 100,000 training images were split 80/20 into training and validation; the official 20,000 test images were kept separate.
  - OpenFake subset: 2,000/500/500 images, taken from the official OpenFake splits.
- **Classes implemented:** 2 classes: FAKE (AI-generated), REAL (real images). Both datasets are balanced.
- **Preprocessing applied:**
  - CIFAKE: RGB conversion, ToTensor(), normalization (mean = 0.5, standard deviation = 0.5), DataLoader preparation (batch size = 64)
  - OpenFake: resized to 224 × 224, saved as JPEG (quality 90), ImageNet normalization, random horizontal flip (training only), DataLoader preparation (batch size = 16)
- **Why OpenFake was added:** The CIFAKE model scored well on its own test set but did not work on a real-world AI-generated image. CIFAKE images are only 32 × 32 pixels, far from the quality of real pictures. OpenFake has high-quality, real-world style images, so it is a better basis for testing with real-world images.
 
Images per class in each split:
 
| Class | CIFAKE Train + Val | CIFAKE Test | OpenFake Train | OpenFake Val | OpenFake Test |
|-------|--------------------|-------------|----------------|--------------|---------------|
| FAKE | 50,000 (combined) | 10,000 | 1,000 | 250 | 250 |
| REAL | 50,000 (combined) | 10,000 | 1,000 | 250 | 250 |
 
## 2. Training Progress
 
**Current Metrics:**
 
CIFAKE CNN (best checkpoint, epoch 35):
 
| Metric | Train | Val | Test |
|--------|-------|-----|------|
| Loss | 0.0799 | 0.1106 | - |
| Accuracy | 96.90% | 96.00% | 95.92% |
| Precision (macro) | - | - | 0.9593 |
| Recall (macro) | - | - | 0.9592 |
| F1-score (macro) | - | - | 0.9592 |
 
OpenFake ResNet18 (best checkpoint, epoch 9):
 
| Metric | Train | Val | Test |
|--------|-------|-----|------|
| Loss | 0.5823 | 0.5959 | - |
| Accuracy | 70.30% | 67.20% | 64.60% |
| Precision (macro) | - | 0.6731 | 0.6470 |
| Recall (macro) | - | 0.6720 | 0.6460 |
| F1-score (macro) | - | 0.6715 | 0.6454 |
| ROC-AUC | - | 0.7479 | 0.6930 |
 
*Precision, recall, F1-score and ROC-AUC were computed on the validation and test sets only; training was tracked with loss and accuracy.*
 
Per-class results on the test sets:
 
| Class | CIFAKE Precision | CIFAKE Recall | CIFAKE F1 | OpenFake Precision | OpenFake Recall | OpenFake F1 |
|-------|------------------|---------------|-----------|--------------------|-----------------|-------------|
| FAKE | 0.9538 | 0.9652 | 0.9594 | 0.6594 | 0.6040 | 0.6305 |
| REAL | 0.9648 | 0.9532 | 0.9590 | 0.6347 | 0.6880 | 0.6603 |
 
The CIFAKE CNN treats both classes almost equally well. The OpenFake model leans slightly toward REAL: it catches only 60.4% of the AI-generated images but correctly keeps 68.8% of the real ones. Its training accuracy (70.30%) is also low and close to its validation accuracy (67.20%), which indicates underfitting rather than overfitting, since only the final layer was trained.
 
**Model comparison:**
 
| | CIFAKE CNN | OpenFake ResNet18 |
|---|-----------|-------------------|
| Dataset | CIFAKE (32 × 32 images) | OpenFake subset (1024 × 1024 originals, resized to 224 × 224) |
| Model | Custom CNN, 3 convolutional blocks | ImageNet-pretrained ResNet18, final layer trained |
| Trainable parameters | 93,954 | 1,026 (of 11,177,538) |
| Training | 50 epochs (best at epoch 35), Colab GPU | 10 epochs (best at epoch 9), CPU |
| Train / Val / Test images | 80,000 / 20,000 / 20,000 | 2,000 / 500 / 500 |
| Test accuracy | 95.92% | 64.60% |
| Test macro F1-score | 0.9592 | 0.6454 |
| Real-world image test | Failed (AI image classified as REAL, 99.72%) | Correct on 2 single images, with low confidence (about 58% to 60%) |
 
The two test accuracies are not directly comparable, because they come from different test sets. The CIFAKE score reflects how well the model learned the patterns of one low-resolution dataset, while the OpenFake test is a harder and more realistic benchmark. The CIFAKE model's high score therefore did not carry over to real-world images.
 
**Real-world image test (my own images, exploratory, single images):**
 
| Model | Test image | Prediction | Result |
|-------|------------|------------|--------|
| CIFAKE CNN | AI-generated image (Gemini) | REAL (99.72%) | ❌ Wrong |
| OpenFake ResNet18 | AI-generated image (Gemini) | FAKE (60.38%) | ✅ Correct, low confidence |
| OpenFake ResNet18 | Phone photo of an AI-generated picture | FAKE (58.44%) | ✅ Correct, low confidence |
 
These are single-image tests, so they are exploratory and do not measure accuracy. A photo of a picture also removes many of the generator's pixel-level traces, so the third test is a hard case. A larger test with original image files is planned.
 
## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| GPU connection taking too long | ✅ Addressed | Continued development using CPU instead of waiting for GPU access |
| Hugging Face authentication warning | ✅ Resolved | Datasets downloaded successfully without authentication |
| Low-resolution images | ✅ Understood | Confirmed CIFAKE images are 32×32 pixels; nearest-neighbor interpolation used for clearer visualization |
| CIFAKE model did not work on real-world images | ✅ Addressed | Added the OpenFake dataset (high-quality, real-world style images) and trained a ResNet18 model on it |
| OpenFake accuracy is low (64.60%) | 🔄 In progress | The model underfits because only the final layer was trained; improvements are planned (see Section 4) |
| Small OpenFake test set (500 images) | 📝 Limitation | Differences of a few percentage points are treated as noise |
| OpenFake subset is only a small part of the dataset | 📝 Limitation | Images were taken in streaming order, so the variety of AI generators in the subset is unknown; results may not represent all generators |
| Real-world tests use single images only | 📝 Limitation | These are exploratory; a larger own-image test set is planned |
| Single training run per model | 📝 Limitation | Results were not averaged over several runs, so small differences are not conclusive |
 
## 4. Next Steps (Before Final Submission)
- [x] Complete CIFAKE training (50 epochs) and test evaluation
- [x] Test the CIFAKE model on a real-world image and revise the dataset
- [x] Train and evaluate the OpenFake ResNet18 baseline
- [ ] Improve the OpenFake model (fine-tune more layers, use more and shuffled training images, add augmentation) and compare each change against the 64.60% baseline
- [ ] Build a simple web UI
- [ ] Record 5-min demo video
- [ ] Write complete README.md with results
 
