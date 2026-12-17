# Deep Learning
Implementation and training of deep learning models with PyTorch. Programs include data preprocessing, model architecture implementation, checkpointing, and visualization of model results.

## File explanations
- `linear classifier.ipynb` — Linear classification baseline
- `mnist.ipynb` — MNIST handwritten digit classification using a simple Dense model
- `cat_dog_classifier.ipynb` — Binary image classifier for cats vs. dogs. Includes image augmentation, a CNN architecture, training with validation monitoring, checkpointing, and inference on sample images.
- `segment_model.ipynb` — Image segmentation model implementation and training. Covers mask preprocessing, loss function for segmentation, and visualization of predicted masks against ground truth.
- `sam_test.ipynb` — Experiments with the Segment Anything Model (SAM): loading pretrained weights, point/box prompt inference, and visualizing segmentation masks. Focused on inference and testing rather than training.
- `weather_forecast.ipynb` — Time-series forecasting for weather data. Includes sequence preprocessing, a recurrent neural network, training with temporal validation split, and comparison of predicted vs. actual series.
  
## Requirements
Each notebook may have its own dependencies. General requirements:
```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn jupyter
```
For SAM experiments, additionally:
```bash
pip install segment-anything
```
Model weights and datasets are NOT included in this repository. Download links and expected paths are noted in each notebook.

## Usage
1. Clone the repository and install dependencies.
2. Launch Jupyter from the repository root:
```bash
jupyter notebook
```
3. Open the notebook of interest and run cells sequentially. Notebooks use relative paths and assume execution from their own directory.

## Notes
1. Training outputs (checkpoints, logs, runs/) are excluded from version control.
2. Large datasets and pretrained weights must be obtained separately; see the corresponding notebook for the source.
