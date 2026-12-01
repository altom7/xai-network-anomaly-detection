# Explainable AI Network Anomaly Detection

An explainable and uncertainty-aware cybersecurity machine learning project built with Python, PyTorch, SHAP, and Streamlit.

This research prototype uses a neural network to classify network traffic as normal or potentially malicious, estimate prediction uncertainty, explain model decisions, and prioritize security alerts for analyst investigation.

## Project Overview

Traditional intrusion detection systems can generate large numbers of alerts without explaining why traffic was classified as suspicious.

This project explores how machine learning, explainable AI, and uncertainty estimation can support security analysts through more interpretable network anomaly detection.

The system includes:

- **Network Anomaly Detection:** A PyTorch neural network that classifies normal and malicious traffic.
- **Uncertainty Estimation:** Monte Carlo Dropout with 30 prediction passes to measure prediction variability.
- **Explainable AI:** SHAP feature attribution to identify network characteristics influencing predictions.
- **Security Alert Triage:** Experimental P1 and P2 investigation priorities based on attack probabilities and uncertainty.
- **Interactive Dashboard:** A Streamlit interface for exploring security alerts, prediction metrics, SHAP visualizations, and investigation recommendations.

## Technologies Used

**Programming:** Python

**Machine Learning:** PyTorch, scikit-learn, NumPy, pandas

**Explainable AI:** SHAP DeepExplainer

**Uncertainty Estimation:** Monte Carlo Dropout

**Visualization:** Matplotlib, Streamlit

**Development:** GitHub, GitHub Codespaces

## Dataset and Methodology

The project uses the KDD Cup 1999 network intrusion detection dataset, containing labeled network connection records.

The workflow includes:

1. Loading and preparing network traffic data.
2. Encoding categorical variables and standardizing numerical features.
3. Splitting the data into training and testing sets.
4. Training a PyTorch neural network for binary attack classification.
5. Evaluating precision, recall, accuracy, F1-score, and ROC-AUC.
6. Estimating prediction uncertainty through repeated dropout-enabled inference.
7. Generating SHAP feature explanations.
8. Assigning experimental security alert priorities.
9. Visualizing and exporting investigation results.

## Model Evaluation Results

Two experiments were conducted to evaluate performance and investigate duplicate-record effects.

| Metric | Original Experiment | Deduplicated Experiment |
|---|---:|---:|
| Accuracy | 99.91% | 99.82% |
| Precision | 97.90% | 88.09% |
| Recall | 99.53% | 97.21% |
| F1-Score | 98.71% | 92.42% |
| False Positives | 18 | 33 |
| False Negatives | 4 | 7 |

### Deduplicated Validation

Additional analysis discovered identical network feature records appearing across the original training and testing sets.

To improve evaluation quality, duplicate feature records were removed before creating a separate train/test split.

**Validation findings:**

- Original dataset sample: 100,655 records
- Duplicate records removed: 11,820
- Unique records retained: 88,835
- Training records: 66,626
- Testing records: 22,209
- Exact train/test feature overlap: 0.00%
- Conflicting feature-label patterns detected: 0

The deduplicated model achieved a 92.42% F1-score and 97.21% recall.

These results describe performance on a historical, randomly split dataset and should not be interpreted as validated real-world intrusion detection performance.

## Explainable AI with SHAP

SHAP provides feature-level explanations of the neural network's predictions.

The project generates both global feature-importance summaries and individual prediction explanations.

### Overall Feature Importance

![SHAP Feature Importance](shap_feature_importance.png)

### Individual Attack Explanation

![Individual SHAP Attack Explanation](shap_individual_attack.png)

Positive SHAP contributions push the model's output toward the attack class, while negative contributions push it toward normal traffic.

SHAP contributions are measured on the model's raw logit scale.

## Security Alert Triage

The project uses experimental rules to prioritize network traffic requiring investigation.

- **P1 — High:** Strong, relatively stable attack predictions.
- **P2 — Review:** Suspicious or uncertain predictions requiring additional analysis.
- **Monitor:** Records that do not meet the current investigation thresholds.

In the original experiment, the system identified 829 P1 alerts and 119 P2 alerts out of 25,164 test records.

These are model-generated investigation priorities, not confirmed security incidents.

## Interactive Security Monitoring Dashboard

The Streamlit dashboard provides:

- Network traffic and security alert summaries
- Interactive priority filtering
- Attack probability versus uncertainty visualizations
- SHAP feature-importance charts
- Individual security alert investigation details
- Analyst triage reasons and recommended actions
- CSV report downloads

### Security Alert Priority Visualization

![Security Alert Priority Summary](security_alert_priority_summary.png)

The dashboard currently displays results from the original experiment. The deduplicated validation experiment is maintained separately.

The SHAP visualizations are pre-generated explanations rather than dynamically calculated explanations for every selected alert.

## Running the Project

The project can be run using Python in GitHub Codespaces or a compatible local development environment.

### Install Dependencies

Create and activate a virtual environment, then install the required packages:

`python -m pip install torch scikit-learn pandas numpy shap matplotlib streamlit`

### Run Network Anomaly Detection

`python xai_anomaly_detector.py`

The script trains and evaluates the model and generates security analysis outputs. The dataset may need to be downloaded during the first run.

### Launch the Dashboard

`python -m streamlit run dashboard.py`

Open the Streamlit application using the local or forwarded browser address.

### Run the Deduplicated Validation Experiment

From the project root:

`cd validation_dedup`

`python xai_anomaly_detector.py`

Validation metrics are saved to `final_validation_metrics.csv` inside the validation folder.

## Project Limitations

This is an educational and research prototype, not a production intrusion detection system.

Current limitations include:

- The KDD Cup 1999 dataset is historical and may not represent modern network traffic.
- A deduplicated random split does not eliminate every possible source of dataset bias or dependence.
- The model has not been independently validated on live network traffic or an external dataset.
- Prediction probabilities have not been formally calibrated.
- Security alert priorities use experimental thresholds.
- The dashboard analyzes previously generated results rather than monitoring live network connections.

## Future Improvements

Planned enhancements include evaluation on newer intrusion detection datasets, probability calibration, stronger out-of-distribution testing, on-demand SHAP explanations, and integration with security monitoring tools.

## Project Purpose

This project demonstrates practical applications of cybersecurity analytics, machine learning, explainable AI, and uncertainty estimation in a simulated Security Operations Center workflow.

It is intended as a technical portfolio project highlighting model development, security alert analysis, data validation, and interpretable AI.
