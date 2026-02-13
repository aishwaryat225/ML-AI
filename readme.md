# Fashion Image Classifier (TensorFlow + Transfer Learning)

Small practice project: classify clothing images from Fashion-MNIST into 10 categories using a pretrained MobileNetV2 backbone.

## Setup (Conda)
```bash
conda create -n fashion-tf python=3.11 pip
conda activate fashion-tf
pip install --upgrade pip
pip install tensorflow tensorflow-datasets matplotlib scikit-learn pillow 