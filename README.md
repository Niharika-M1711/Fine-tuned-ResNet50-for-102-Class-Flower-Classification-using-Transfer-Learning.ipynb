# Fine-tuned-ResNet50-for-102-Class-Flower-Classification-using-Transfer-Learning.ipynb

%%writefile README.md

# Deep Learning Assignment — Project 11
## Image Classification with Transfer Learning

### Reg No: 23MSD7023
### Institution: VIT Andhra Pradesh
### Program: MSc Data Science

---

### Problem Statement
Use a pre-trained model like VGG16 or ResNet to classify images
from the Flower dataset. Fine-tune the model for improved performance.

---

### Dataset
- Name: Oxford Flowers 102
- Classes: 102 flower species
- Train: 1020 images (10 per class)
- Validation: 1020 images
- Test: 6149 images

---

### Deep Learning Concepts Covered
- Convolutional Neural Networks (CNN)
- Transfer Learning
- Feature Extraction
- Fine-Tuning
- Data Augmentation
- Callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)
- Overfitting and Dropout Regularization

---

### Model Architecture
Base Model  : ResNet50 pre-trained on ImageNet
              (weights learned from 1.2M images, 1000 classes)

Custom Head :
  GlobalAveragePooling2D  — reduces (7,7,2048) to (2048,)
  Dense(256, relu)        — learns flower-specific patterns
  Dropout(0.5)            — prevents memorization
  Dense(102, softmax)     — predicts across 102 flower classes

---

### Training Strategy

Stage 1 — Feature Extraction
  Base frozen (23.5M parameters locked)
  Only custom head trained (550K parameters)
  Learning rate : 1e-4
  Epochs        : 15
  Val Accuracy  : 71.57%

Stage 2 — Fine-Tuning
  Last 30 layers of ResNet50 unfrozen
  Learning rate : 1e-5 (10x smaller to protect pre-trained weights)
  Epochs        : 20
  Val Accuracy  : 82.35%

---

### Results

| Metric              | Value   |
|---------------------|---------|
| Stage 1 Val Acc     | 71.57%  |
| Stage 2 Val Acc     | 82.35%  |
| Test Accuracy       | 80.00%  |
| Top-5 Accuracy      | 92.86%  |
| Fine-Tuning Gain    | +10.78% |

---

### Key Findings
- Transfer learning is highly effective when training data is small
- Fine-tuning later layers adapts ImageNet knowledge to flowers
- Top-5 accuracy of 92.86% shows strong generalization on unseen data
- Class 50 was the most over-predicted class due to visual similarity
  with multiple other flower species

---

### How to Run
1. Open notebook in Google Colab
2. Set runtime to T4 GPU (Runtime > Change runtime type)
3. Run all cells in order

---

### Tech Stack
- Python 3
- TensorFlow 2.20.0
- TensorFlow Datasets
- ResNet50 (Keras Applications)
- NumPy
- Matplotlib / Seaborn
- Scikit-learn
