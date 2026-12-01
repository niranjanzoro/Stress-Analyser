# Error Analysis Summary -- Stress Model

- **Total Test Set Size:** 220
- **Correctly Classified:** 206 (93.64%)
- **Misclassified:** 14 (6.36%)

## Confusion Matrix (True Rows, Predicted Columns)

        Low  Medium  High
Low      67       7     0
Medium    1      66     6
High      0       0    73

## Key Patterns Observed
1. **Adjacent Class Confusion:** Out of 14 misclassifications, 7 are Low predicted as Medium, 6 are Medium predicted as High, and 1 is Medium predicted as Low. There are 0 extreme confusions (Low <-> High is completely 0).
2. **Boundary Cases:** Students on the border between categories (e.g., intermediate anxiety scores combined with conflicting environmental factors) show moderate probability spread.
3. **High Class Precision & Recall:** High stress has 100% recall (73/73 true High detected) and 92.4% precision (6 false positives from Medium), ensuring sensitive early-awareness screening.
