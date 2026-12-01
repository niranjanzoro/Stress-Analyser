# Stress Model Error Analysis Report

**Target:** `stress_level` (Multi-class: Low, Medium, High)  
**Dataset:** Genuine Kaggle Student Stress Factors Dataset ($N=1100$, 20 features)  
**Partition:** 80% Train ($N=880$), 20% Held-Out Test ($N=220$)  
**Best Model:** Support Vector Classifier (Linear Kernel, $C=10$)  
**Evaluation Standard:** 5-Fold Stratified Cross-Validation + Untouched Held-Out Test Set  

---

## 1. Overall Performance Metrics (Held-Out Test Set)

| Metric | Score |
|---|---|
| Test Accuracy | 84.55% (186 / 220 correct) |
| Macro F1-Score | 84.62% |
| Macro Precision | 84.99% |
| Macro Recall | 84.55% |
| 5-Fold CV Macro F1 | 90.26% +/- 2.83% |
| Naive Baseline (Dummy Most-Frequent) | 33.64% Acc / 16.78% Macro F1 |
| Naive Baseline (Dummy Stratified) | 33.18% Acc / 33.19% Macro F1 |

---

## 2. Confusion Matrix Breakdown

Evaluated on the 220 held-out test instances with class ordering `[Low, Medium, High]`:

```
               Predicted Low   Predicted Medium   Predicted High    Total True (Support)
True Low            60                5                  9                  74
True Medium          2               61                  9                  72
True High            7                2                 65                  74
Total Pred          69               68                 83                 220
```

### Class-Specific Diagnostics

* **Low Stress:**
  * Recall / Sensitivity: $\frac{60}{74} = 81.08\%$
  * Precision: $\frac{60}{69} = 86.96\%$
  * Primary Confusion: 9 instances predicted as High, 5 as Medium.
* **Medium Stress:**
  * Recall / Sensitivity: $\frac{61}{72} = 84.72\%$
  * Precision: $\frac{61}{68} = 89.71\%$
  * Primary Confusion: 9 instances predicted as High, 2 as Low.
* **High Stress:**
  * Recall / Sensitivity: $\frac{65}{74} = 87.84\%$
  * Precision: $\frac{65}{83} = 78.31\%$
  * Primary Confusion: 7 instances predicted as Low, 2 as Medium.

---

## 3. Detailed Error Patterns & Borderline Case Inspection

Total test errors: **34 instances** (15.45% error rate).

### Pattern 1: Conflicting Multidimensional Indicators (High mistaken for Low)
* **Example (Instance #511):** True = High, Predicted = Low.
  * *Profile:* `anxiety_level`: 18 (elevated), `depression`: 11, `sleep_quality`: 0 (very poor), but `noise_level`: 0, `living_conditions`: 0, `headache`: 0, `blood_pressure`: 1.
  * *Mechanism:* The student exhibits severe psychological symptoms (anxiety) without concurrent physiological or somatic symptoms (normal blood pressure, no headaches). The linear decision boundary weights physical indicators alongside psychological ones, pulling the composite score toward the Low cluster.

### Pattern 2: Severe Single-Domain Distress in Moderate Students (Medium mistaken for High)
* **Example (Instance #9):** True = Medium, Predicted = High.
  * *Profile:* `depression`: 27 (maximum score), `anxiety_level`: 6 (low), `sleep_quality`: 1.
  * *Mechanism:* An extreme score on a single dominant feature (depression = 27) shifts the class probability vector heavily toward High, even though holistic lifestyle factors indicate Moderate stress.

### Pattern 3: Adjacent Boundary Ambiguity (Low vs Medium)
* **Example (Instance #360):** True = Low, Predicted = Medium.
  * *Profile:* `anxiety_level`: 17, `depression`: 17, but `sleep_quality`: 5 (excellent) and `study_load`: 0.
  * *Mechanism:* Borderline cases with mixed protective factors (sleep quality = 5) and moderate strain fall near the hyper-plane separating Low and Medium.

---

## 4. Key Takeaways & Recommendations

1. **Robust Generalization:** The model achieves 84.55% test accuracy across three balanced classes, outperforming chance baselines (33.18%) by over 51 percentage points.
2. **Conservative Screening Value:** Sensitivity for High stress is 87.84%, meaning fewer than 13% of high-stress students are missed.
3. **Probabilistic Presentation:** Because boundary ambiguity exists for mixed-profile students, the user interface must present full **Predicted Class Probabilities** rather than hard thresholded labels, enabling students to see when their profile is borderline.
