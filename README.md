# Brain Tumor MRI Classifier with Integrated Gradients

A lightweight custom CNN that classifies brain MRI scans as **glioma, meningioma, pituitary tumor or no tumor**, explains each prediction with **Integrated Gradients**, and runs behind a simple web interface.

The key step in this project was finding and removing **data leakage**: more than half of the public dataset consisted of near-duplicate images, which let the model "recognize" test images it had effectively already seen. All results below are on a de-duplicated, leakage-free split.

## Results

| Metric | Score |
|---|---|
| Test accuracy | **95.6%** (479 / 501 correct) |
| Best validation accuracy | 96.8% |
| Test loss | 0.178 |
| Macro F1 | 0.96 |

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Glioma | 0.96 | 0.97 | 0.96 | 143 |
| Meningioma | 0.93 | 0.93 | 0.93 | 130 |
| No tumor | 0.94 | 0.99 | 0.96 | 77 |
| Pituitary | 0.99 | 0.95 | 0.97 | 151 |

## Finding the data leakage

The [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) contains many near-identical slices. When near-duplicates land on both sides of the train/test split, the test score is inflated, because the model is tested on images almost identical to ones it trained on.

I computed a 64-bit **perceptual (average) hash** for every image and kept only one image per hash:

| Class | Before | After de-duplication |
|---|---|---|
| Glioma | 1,621 | 952 |
| Meningioma | 1,775 | 864 |
| No tumor | 2,000 | 517 |
| Pituitary | 1,757 | 1,006 |
| **Total** | **7,153** | **3,339** (3,814 removed, 53%) |

The cleaned data was split 70 / 15 / 15 (stratified) **after** de-duplication, so no near-duplicate can cross the split.

## Handling the smaller, imbalanced dataset

- **Offline augmentation (training set only):** 5 augmented copies per training image (rotation, shifts, zoom, brightness, horizontal flip), growing the training set from 2,337 to 14,022 images.
- **Class weighting:** balanced class weights, since "no tumor" lost the most images during de-duplication.

## Model

A custom CNN trained from scratch, about 1.24M parameters, roughly 3.5× smaller than EfficientNetB0 (4.38M), which repeatedly ran out of memory on a free GPU.

- Input 160 × 160 × 3, with normalization inside the model so training and inference preprocessing are identical
- 4 convolutional blocks (32 → 64 → 128 → 256 filters), each with two 3×3 convolutions, batch normalization, ReLU, max pooling and dropout
- Global average pooling → dense layer with L2 regularization and dropout → softmax over 4 classes
- Early stopping and learning-rate reduction; best weights restored from epoch 37 of 40

## Explainability: Integrated Gradients

For each prediction, Integrated Gradients (Sundararajan et al., 2017) measures how much each pixel contributes as the image is faded in from a black baseline over 50 steps. The output is a 3-panel figure: the original MRI, the attribution heatmap and an overlay. Attributions were inspected for both correct and misclassified test images.

## Web application

A Flask app served through ngrok lets a user upload an MRI scan and see the predicted class, the probabilities for all four classes and the Integrated Gradients overlay.

## How to run

1. Open `brain-tumor-mri-classifier.ipynb` in Kaggle or Colab with a GPU.
2. Point `BASE_DATA_DIR` to the dataset folder.
3. Run the cells in order: preprocessing → de-duplication → split → augmentation → training → evaluation → Integrated Gradients.
4. For the web app, add your own ngrok token (`ngrok.set_auth_token("YOUR_TOKEN")`) and run the last section.

## Limitations

- After de-duplication the dataset is small (3,339 images); clinical use would need far more data and multi-site validation.
- Meningioma remains the hardest class (0.93 recall).
- Average hashing catches identical and near-identical images but not every visually similar slice.
- The web app runs from a notebook session and is not a production deployment.

## Tech stack

Python · TensorFlow / Keras · OpenCV · NumPy · scikit-learn · Matplotlib · Flask · pyngrok

*For educational and research purposes only. Not a medical diagnostic tool.*
