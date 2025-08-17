# SegFormer for Polyp Segmentation

A PyTorch implementation of the SegFormer model for medical polyp segmentation in endoscopic images.

## Overview

This repository contains a PyTorch implementation of SegFormer for polyp segmentation. SegFormer is a simple, efficient, and powerful semantic segmentation framework built on Transformers. This implementation is specifically designed for medical polyp detection and segmentation in endoscopic images, which is crucial for early detection of colorectal cancer.

## Features

- Implementation of SegFormer architecture with multiple variants (B0-B5)
- Training pipeline with data augmentation
- Evaluation on multiple polyp segmentation datasets
- Visualization tools for segmentation results
- Support for various metrics (Dice, IoU, Precision, Recall, etc.)

## Requirements

- Python 3.7+
- PyTorch 1.7.0+
- torchvision 0.8.0+
- NumPy
- Pillow
- tqdm
- Matplotlib
- scikit-learn
- tensorboard
- einops
- timm 0.4.12+

You can install all requirements using:

```bash
pip install -r requirements.txt
```

## Dataset

### Datasets Used

This project uses the following polyp segmentation datasets:
- **Kvasir**: A comprehensive dataset for gastrointestinal polyp detection
- **CVC-ClinicDB**: A database of colonoscopy images with polyp segmentation
- **CVC-ColonDB**: A database for assessment of polyp detection methods
- **CVC-T**: Additional dataset for testing polyp detection methods
- **ETIS-Larib**: Endoscopic images with ground truth for polyp segmentation

### Data Split

The dataset split follows this methodology:
- **Training**: 90% of the Kvasir and CVC-ClinicDB datasets
- **Testing**: The remaining 10% of Kvasir and CVC-ClinicDB datasets, plus all images from CVC-ColonDB, CVC-T, and ETIS-Larib datasets

This strategy allows for comprehensive evaluation across multiple datasets with different characteristics.

### Dataset Structure

The expected dataset structure is:

```
Data/
├── TrainDataset/
│   ├── image/
│   └── mask/
└── TestDataset/
    ├── CVC-300/
    │   ├── images/
    │   └── masks/
    ├── CVC-ClinicDB/
    │   ├── images/
    │   └── masks/
    ├── CVC-ColonDB/
    │   ├── images/
    │   └── masks/
    ├── ETIS-LaribPolypDB/
    │   ├── images/
    │   └── masks/
    └── Kvasir/
        ├── images/
        └── masks/
```

## Usage

### Training

To train the model:

```bash
python main.py --mode train --variant B1 --epochs 100 --batch_size 8 --output_dir output/segformer_b1
```

### Testing

To test a trained model:

```bash
python main.py --mode test --variant B1 --checkpoint output/segformer_b1/best_model.pth --output_dir output/segformer_b1_results
```

### Train and Test

To train and then immediately test:

```bash
python main.py --mode train_test --variant B1 --epochs 100 --batch_size 8 --output_dir output/segformer_b1_full
```

### Parameters

- `--variant`: SegFormer variant to use (B0-B5)
- `--img_size`: Input image size (default: 352)
- `--num_classes`: Number of output classes (default: 1 for binary segmentation)
- `--output_dir`: Output directory for results
- `--batch_size`: Batch size (default: 8)
- `--epochs`: Number of training epochs (default: 100)
- `--lr`: Initial learning rate (default: 1e-4)
- `--min_lr`: Minimum learning rate (default: 1e-6)
- `--weight_decay`: Weight decay for optimizer (default: 1e-4)
- `--val_interval`: Validation interval during training (default: 1)
- `--save_interval`: Model saving interval (default: 10)
- `--checkpoint`: Path to model checkpoint for testing

## Model Architecture

SegFormer is a transformer-based architecture designed for semantic segmentation tasks. It consists of:

1. Hierarchical Transformer Encoder with efficient self-attention
2. Lightweight All-MLP decoder for fusing multi-level features
3. Overlap patch embedding to capture local context

This implementation provides different model variants (B0-B5) with varying capacities to suit different computational constraints.

## Evaluation Metrics

The model is evaluated using the following metrics:
- Dice Coefficient
- Intersection over Union (IoU)
- Precision
- Recall
- Specificity
- Accuracy

## Visualizations

The evaluation script generates visualizations showing:
- Original endoscopy images
- Ground truth segmentation masks
- Predicted segmentation masks

These visualizations are saved in the output directory for each test dataset.

## Citation

If you use this code for your research, please cite the original SegFormer paper:

```
@article{xie2021segformer,
  title={SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers},
  author={Xie, Enze and Wang, Wenhai and Yu, Zhiding and Anandkumar, Anima and Alvarez, Jose M and Luo, Ping},
  journal={arXiv preprint arXiv:2105.15203},
  year={2021}
}
```

## License

[MIT License](LICENSE) 