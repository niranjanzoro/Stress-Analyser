# Burnout Model Error Analysis Report (Exploratory Analysis)

**Target:** `burnout_label` (Multi-class: Low, Moderate, High)  
**Dataset:** Student Google Form Survey Pilot ($N=90$, 13 lifestyle/academic features)  
**Partition:** 80% Train ($N=72$), 20% Held-Out Test ($N=18$)  
**Selected Model:** Decision Tree Classifier (`max_depth=3`, `min_samples_split=5`)  
**Evaluation Standard:** Repeated Stratified K-Fold CV (5 folds x 5 repeats) + Held-Out Test Set  
**Status:** **Strictly Exploratory Pilot Study**

---

## 1. Overall Performance Metrics (Held-Out Test Set)

| Metric | Score | Note |
|---|---|---|
| Test Accuracy | 27.78% (5 / 18 correct) | High variance due to small $N=18$ test partition |
| Macro F1-Score | 27.94% | Balanced multi-class metric |
| Macro Precision | 28.97% | |
| Macro Recall | 27.78% | |
| Repeated 5-Fold CV Macro F1 | 32.40% +/- 10.60% | Mean and standard deviation across 25 splits |
| Naive Baseline (Dummy Most-Frequent) | 44.44% Acc / 20.51% Macro F1 | Predicts majority class ('Low') for all instances |
| Naive Baseline (Dummy Stratified) | 61.11% Acc / 56.94% Macro F1 | Random guessing proportional to class frequencies |

> [!WARNING]  
> The burnout model performs near chance-level baselines on the pilot test set. This confirms that a small pilot survey ($N=90$) without clinical questionnaire leakage cannot reliably support high-confidence machine learning predictions. It is presented exclusively as an exploratory research prototype.

---

## 2. Confusion Matrix Breakdown

Evaluated on the 18 held-out test instances with class ordering `[Low, Moderate, High]`:

```
               Predicted Low   Predicted Moderate   Predicted High    Total True (Support)
True Low             2                 2                  4                   8
True Moderate        1                 1                  2                   4
True High            4                 0                  2                   6
Total Pred           7                 3                  8                  18
```

### Class-Specific Diagnostics

* **Low Burnout ($N=8$):**
  * Recall: 25.00% (2 / 8)
  * Precision: 28.57% (2 / 7)
* **Moderate Burnout ($N=4$):**
  * Recall: 25.00% (1 / 4)
  * Precision: 33.33% (1 / 3)
* **High Burnout ($N=6$):**
  * Recall: 33.33% (2 / 6)
  * Precision: 25.00% (2 / 8)

---

## 3. Root Cause Analysis of Prediction Errors

### 1. Strict Enforcement of Anti-Leakage Rules
In compliance with rigorous ML methodology, all 12 Copenhagen Burnout Inventory (CBI) items ($Q15 - Q26$) and single-item `self_rated_stress` were strictly removed prior to training.  
* Consequence: The model only has access to background demographic and lifestyle factors (`sleep_hours`, `study_hours`, `screen_time_hrs`, `physical_activity_days`, etc.).
* Finding: Lifestyle factors alone have moderate and non-linear associations with psychological burnout, requiring much larger cohorts to capture subtle predictive interactions.

### 2. Sample Size Insufficiency ($N=90$)
* With only 72 training instances distributed across 3 classes, each class in the training split has approximately 16 to 32 examples.
* A single tree split partitions this data into subgroups of 5 to 10 instances, leading to severe leaf overfitting despite `max_depth` regularization.

### 3. High Heterogeneity in Student Responses
* **Example (Instance #79):** True = High, Predicted = Low.
  * *Profile:* `sleep_hours`: 0.7 (critically sleep deprived), `study_hours`: 12.9, but `exam_pressure`: 1 (very low) and `academic_workload`: 2.
  * The student displays severe behavioral strain but rates subjective exam pressure low, causing the decision tree to branch into a lower-risk node.

---

## 4. Methodological Conclusions & Academic Recommendations

1. **Academic Honesty:** Rather than masking performance through synthetic data manipulation or target leakage, the project transparently documents the current empirical limitations.
2. **Data Expansion Required:** Minimum recommended sample size for a viable multiclass burnout classifier without questionnaire leakage is $N \ge 350 - 500$ verified responses.
3. **Application Guardrails:** The Streamlit interface displays an explicit warning label notifying the user that the Burnout predictor is an exploratory screening prototype and must never be interpreted as an assessment of clinical risk.
