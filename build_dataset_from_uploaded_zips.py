"""Reference builder used to convert the uploaded mixed-format datasets into the YOLO 8-class structure.

This project zip already includes a prepared dataset folder. Keep this script for future rebuilds when new class zip files arrive.
Supported examples:
- Roboflow YOLO/segmentation labels -> YOLO bbox labels
- TensorFlow CSV annotations -> YOLO labels
- VOC XML annotations -> YOLO labels
- image-only classification folders -> full-image YOLO boxes
"""
print('This is a reference placeholder. The prepared dataset is already included in dataset/.')
print('Use validate_dataset.py and train_transfer_updated.py for training.')
