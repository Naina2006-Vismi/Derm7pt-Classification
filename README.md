# Derm7pt Classification - Applied Computer Vision Case Study

## 📋 Project Overview

This repository contains a comprehensive case study on **Dermatology Image Classification and Segmentation** using the Derm7pt dataset. The project implements deep learning models for skin lesion classification with focus on melanoma detection and lesion segmentation.

## 🎯 Project Objectives

1. **Classification Task (Task 1)**: Build and train convolutional neural networks to classify skin lesions into diagnostic categories
   - Implements class granularity reduction for simplified diagnosis
   - Uses transfer learning with MobileNetV2 and ResNet50
   - Includes hierarchical and ensemble methods for improved accuracy
   - Applies data augmentation techniques

2. **Segmentation Task**: Segment skin lesions from dermoscopic images
   - Uses U-Net-based architecture
   - Implements custom loss functions (Dice Loss, IoU, BCE-Dice Loss)
   - Evaluates segmentation quality with various metrics

## 📁 Repository Structure

```
├── Task1updated.py                 # Main classification task with full improvements
├── segmentation_task.py            # Segmentation model implementation
├── segmentation_metrics.csv        # Segmentation performance metrics
├── task1_derm7pt_full_model.h5.zip # Trained model (compressed)
├── segmentation_results/           # Visualization of segmentation results
├── Task 1.1.png - Task 1.7.png    # Classification visualizations
├── metrics_table_visualization.png # Performance metrics table
└── README.md                       # This file
```

## 🔧 Dependencies

- **TensorFlow/Keras**: Deep learning framework
- **NumPy & Pandas**: Data manipulation
- **OpenCV (cv2)**: Image processing
- **Scikit-learn**: Model evaluation and preprocessing
- **Matplotlib & Seaborn**: Data visualization

## 📊 Key Features

### Classification Model
- **Transfer Learning**: Pre-trained MobileNetV2 and ResNet50 backbones
- **Data Augmentation**: Rotation, flipping, color jittering for robustness
- **Class Balancing**: Resampling techniques to handle imbalanced data
- **Ensemble Methods**: Hierarchical classification for improved accuracy

### Segmentation Model
- **Custom Loss Functions**: 
  - Dice Coefficient Loss
  - Binary Cross-Entropy + Dice Loss (combined)
  - Intersection over Union (IoU)
- **Metrics**: Precision, Recall, Dice Score, IoU

## 🚀 Usage

### Running Classification
```bash
python Task1updated.py
```

### Running Segmentation
```bash
python segmentation_task.py
```

## 📈 Model Performance

See `segmentation_metrics.csv` for detailed performance metrics on the validation/test set.

## 🎓 Course Information

- **Course**: Applied Computer Vision (ACV)
- **Type**: Case Study
- **Dataset**: Derm7pt (Dermoscopic images for skin lesion analysis)

## 📝 Notes

- The dataset should be placed in the specified `DATASET_PATH` directory
- Update paths in the scripts according to your local setup
- GPU support is recommended for faster training

## ✨ Future Improvements

- Implement additional architectures (DenseNet, EfficientNet)
- Add interpretability methods (Grad-CAM, attention maps)
- Expand to multi-task learning (classification + segmentation)
- Deploy as a web/mobile application

---

**Author**: Applied Computer Vision Student  
**Last Updated**: May 2026
