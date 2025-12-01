# YOLOv3 Knife Detection Project

This project implements a YOLOv3 object detection model to detect various types of knives in X-ray images. It is designed to run both locally and on Kaggle's GPU environment.

## 🎯 Project Goal
To accurately detect and classify five types of knives in security X-ray scans:
1.  **Straight Knife**
2.  **Folding Knife**
3.  **Scissor**
4.  **Utility Knife**
5.  **Multi-tool Knife**

## 📂 Dataset Structure
The project expects the dataset to be organized as follows (standard YOLO format):

```
dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

- **Images**: `.jpg` files.
- **Labels**: `.txt` files with YOLO format (`class_id x_center y_center width height`).

## 🚀 Installation (Local)

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd yolov3_project
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv yolov3_env
    source yolov3_env/bin/activate  # On Windows: yolov3_env\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *Note: This project relies on the `ultralytics/yolov3` repository. The notebook handles cloning it automatically.*

## 💻 Usage

### 1. Data Preparation
If your data is in raw format (separate `_image` and `_annotation` folders), use the provided script to convert it to YOLO format:
```bash
python convert_data.py
```

### 2. Training (Kaggle Recommended)
Due to the computational intensity of training YOLOv3, it is recommended to use the provided Kaggle notebook (`yolov3_kaggle.ipynb`).

1.  Upload your dataset to Kaggle.
2.  Upload `yolov3_kaggle.ipynb` to Kaggle.
3.  Update the `INPUT_ROOT` variable in the notebook to point to your dataset.
4.  Run the notebook. It handles:
    - Environment setup (cloning YOLOv3, installing deps).
    - Data conversion.
    - Training (default: 50 epochs).
    - Inference on validation set.
    - **Sample Visualization**: Displays detection results on 10 random images.
    - **Evaluation**: Plots confusion matrix, precision-recall curves, and loss graphs.

### 3. Local Inference
To run inference locally using trained weights:
```bash
python detect.py --weights path/to/best.pt --source path/to/images --img 640
```

## 📊 Evaluation
The project includes scripts to evaluate model performance:
- `evaluate.py`: Generates plots for loss, precision, recall, and mAP.
- `sample_test.py`: Runs a quick evaluation on a small subset of images.

## 📁 Project Structure
- `yolov3_kaggle.ipynb`: Complete pipeline for Kaggle (Setup -> Train -> Eval).
- `convert_data.py`: Script to convert raw annotations to YOLO format.
- `data.yaml`: YOLO configuration file defining classes and paths.
- `check_labels.py`: Utility to verify label formatting.
- `requirements.txt`: Python dependencies.

## 🤝 Credits
- Base YOLOv3 implementation: [Ultralytics](https://github.com/ultralytics/yolov3)
