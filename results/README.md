# Results

This folder contains the outputs of model experiments, including training and validation plots, confusion matrices, evaluation metrics, prediction examples, and Grad-CAM visualizations.

## Training and Evaluation (Notebook 03)

### Final model
- **Checkpoint:** `best_resnet18.pth` (PyTorch `state_dict`, SHA-256 starts with `25a5f4a7`)
- **Architecture:** ResNet18, ImageNet pretrained, final `fc` layer replaced with 17 outputs
- **Settings:** AdamW, learning rate 1e-4, weight decay 1e-4, batch size 32, epoch 9 of 10
- **Class mapping:** `data/class_mapping.json`
- **Validation accuracy:** 99.61%
- **Test accuracy:** 99.39% (22 / 3,622 misclassified), macro F1 98.89%

Loading the model:
```python
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 17)
model.load_state_dict(torch.load("results/best_resnet18.pth", map_location=device))
model.eval()
```

### Files
| File | Contents |
|---|---|
| `best_resnet18.pth` | Final trained model weights |
| `best_config.json` | Settings of the selected run |
| `experiment_summary.csv` | Best validation results of all 8 training runs |
| `test_metrics.json` | Accuracy, precision, recall and F1 on the test set |
| `classification_report.csv` | Per-class precision, recall and F1-score |
| `confusion_matrix.csv` | Test set confusion matrix (rows: true, columns: predicted) |
| `training_history .csv` | Baseline training history from notebook 02 |
| `logs/` | Per-epoch logs for each run and `training_log.txt` |
| `plots/` | Learning rate, batch size, optimizer and epoch comparisons, final training curves, confusion matrix |

## Explainability (Notebook 04)

`gradcam/` contains the Grad-CAM figures for the final model: heatmaps for every class, all 22 misclassified test images, the most frequent confusion, the leaf and lesion focus measurements, the deletion test and the layer comparison.
