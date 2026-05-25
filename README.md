# Developer_Hub_Corporation_Internship_Tasks

## Task 1: Term Deposit Subscription Prediction

This project builds a robust, end-to-end machine learning classification pipeline designed to predict whether bank customers will subscribe to a term deposit based on the classic Bank Marketing dataset. The primary objective was to move past basic "black-box" modeling to construct a highly interpretable, production-ready framework tailored to real-world business constraints.

### Key Milestones & Methodology

#### 1. Foundational Data Preprocessing
Instead of applying blanket transformations, features were isolated and encoded based on their intrinsic mathematical nature to prevent introducing false geometric relationships into the algorithms:
* **Binary Variables:** Features like `default`, `housing`, `loan`, and the target variable `y` were manually mapped using Label Encoding ($0$ or $1$).
* **Ordinal Variables:** The `education` level was mapped explicitly (`unknown` $\rightarrow 0$, `primary` $\rightarrow 1$, `secondary` $\rightarrow 2$, `tertiary` $\rightarrow 3$) to preserve its natural logical progression.
* **Nominal Variables:** Unordered categorical attributes (`job`, `marital`, `contact`, `month`, `poutcome`) were transformed using Scikit-Learn's `OneHotEncoder(drop='first')` to maintain mathematical validity while avoiding the dummy variable trap.

#### 2. Managing Severe Class Imbalance
Exploratory data analysis revealed a stark class imbalance in the target variable, consisting of roughly **88.30% "No"** and **11.70% "Yes"** responses. Recognizing that standard accuracy metrics would create a false illusion of success (where a naive model always guessing "No" achieves 88.3% accuracy), the evaluation strategy was entirely pivoted toward optimizing **Precision, Recall, and the F1-Score**.

#### 3. Iterative Optimization Strategy
* **Sampling vs. Algorithmic Balancing:** Rigorous experimentation was conducted using SMOTE (Synthetic Minority Over-sampling Technique) combined with both standard and balanced classifiers. The evaluation proved that over-sampling introduced artificial cleanliness that failed to generalize well on real-world test distributions.
* **The Winning Baseline:** An `XGBClassifier` optimized using its internal `scale_pos_weight` ratio and trained on the original data structure emerged as the champion workflow, breaking a strict predictive ceiling to maximize overall class balance.
* **Threshold Tuning:** A custom decision threshold loop was built to slide across probability margins. While lower thresholds captured up to 91% of buyers at the expense of heavy false alarms, a baseline threshold of **0.5** proved to be the absolute mathematical peak, yielding a highly efficient **F1-Score of 0.59** (comprising **47% Precision** and a powerful **79% Recall**).

#### 4. Model Interpretation & Explainability
To ensure the pipeline is transparent and auditable for a banking environment, the final framework integrates:
* **Advanced Evaluation Metrics:** Side-by-side implementations of descriptive Confusion Matrices and Receiver Operating Characteristic (ROC) curves to visualize discriminative power.
* **SHAP Explainability:** Deployment of a SHAP (SHapley Additive exPlanations) `TreeExplainer` to extract individual waterfall plots for specific customer predictions. This safely visualizes exactly which financial indicators push a customer's probability score toward a "Yes" or a "No".
