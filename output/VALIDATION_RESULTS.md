# VALIDATION FRAMEWORK RESULTS

## Summary Comparison

| Method    |   Separation |   Real Score |   AI Score |   Accuracy |   Precision |   Recall |    F1 |   ROC-AUC |   p-value |
|:----------|-------------:|-------------:|-----------:|-----------:|------------:|---------:|------:|----------:|----------:|
| BASELINE  |       0.0301 |       0.9592 |     0.9291 |      0.667 |       0.714 |    0.625 | 0.667 |     0.714 |    0.119  |
| OPTIMIZED |       0.001  |       0.9991 |     0.9981 |      0.667 |       0.667 |    0.75  | 0.706 |     0.786 |    0.0797 |
| ENSEMBLE  |       0.0386 |       0.9782 |     0.9396 |      0.8   |       0.727 |    1     | 0.842 |     0.821 |    0.0198 |

## Confusion Matrices

### BASELINE
```
              Predicted
           AI    Real
Actual AI    5     2
       Real   3     5
```
Sensitivity (Real Detection): 62.5%
Specificity (AI Detection): 71.4%

### OPTIMIZED
```
              Predicted
           AI    Real
Actual AI    4     3
       Real   2     6
```
Sensitivity (Real Detection): 75.0%
Specificity (AI Detection): 57.1%

### ENSEMBLE
```
              Predicted
           AI    Real
Actual AI    4     3
       Real   0     8
```
Sensitivity (Real Detection): 100.0%
Specificity (AI Detection): 57.1%

## Key Findings

✅ **Best overall method**: ENSEMBLE (F1=0.842)
✅ **Best separation**: ENSEMBLE (gap=0.0386)

**Improvement Over Baseline**:
- OPTIMIZED: +-96.6% separation improvement
- ENSEMBLE: +28.5% separation improvement
