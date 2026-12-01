# Target Definitions

## 1. Stress Target (`stress_level`)

* **Dataset Source:** Kaggle (`rxnach/student-stress-factors-a-comprehensive-analysis`) / generated schema.
* **Target Column:** `stress_level`
* **Original Values:** Discrete numerical integers `{0, 1, 2}`.
* **Documented Mapping:**
  * `0` -> **Low**
  * `1` -> **Medium**
  * `2` -> **High**
* **Classification Type:** Multi-class classification (3 mutually exclusive categories).
* **Class Distribution (Full Dataset, N=1100):**
  * `Low` (0): 373 (33.91%)
  * `Medium` (1): 358 (32.55%)
  * `High` (2): 369 (33.55%)
* **Stratified Split Balance (80/20 train/test):**
  * Train set ($N=880$): Low: 299, Medium: 286, High: 295
  * Test set ($N=220$): Low: 74, Medium: 72, High: 74
* **Class Sufficiency Assessment:** All classes exceed the required minimum threshold of 5 observations per fold for 5-fold cross-validation. Every class is well-represented in both training and test partitions (minimum training class count = 286 >= 5).

---

## 2. Burnout Target (`burnout_label`)

* **Dataset Source:** Student Survey (Google Form).
* **Questionnaire Base:** Copenhagen Burnout Inventory (CBI) - Student Version (Kristensen et al., 2005).
* **Items Used for Construction:**
  * Personal Exhaustion subscale: $Q15 - Q20$ (6 items, scored $0, 25, 50, 75, 100$)
  * Study-Related Burnout subscale: $Q21 - Q26$ (6 items, scored $0, 25, 50, 75, 100$)
* **Composite Score Calculation:**
  $$\text{Composite} = \frac{\text{Mean}(Q15..Q20) + \text{Mean}(Q21..Q26)}{2}$$
* **Documented Clinical/Psychometric Cut-offs:**
  * $\text{Composite} < 50$ -> **Low**
  * $50 \le \text{Composite} < 75$ -> **Moderate**
  * $\text{Composite} \ge 75$ -> **High**
* **Leakage Rule (Mandatory):**
  $Q15$ through $Q26$ and self-rated stress are strictly excluded from model feature inputs. They serve solely to derive ground truth labels.
* **Sample Consideration:** Survey samples under $N \approx 200$ are treated explicitly as **exploratory**. Repeated Stratified Cross-Validation is mandated.
