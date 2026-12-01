import numpy as np
import pandas as pd
import torch
import shap


from sklearn.datasets import fetch_kddcup99
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, roc_auc_score

# Set a random seed so experiments can be reproduced
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

print("AI anomaly detection project initialized successfully!")

# Load the KDD Cup 99 network intrusion dataset
print("Loading network traffic dataset...")

dataset = fetch_kddcup99(
    subset="SA",
    percent10=True,
    random_state=42,
    as_frame=True
)

# Convert attack labels into normal (0) or attack (1)
labels = pd.Series(dataset.target).map(
    lambda x: x.decode("utf-8") if isinstance(x, bytes) else str(x)
)

is_anomaly = (labels != "normal.").astype(int)

print("Dataset loaded successfully!")
print("Total network records:", len(labels))
print("Normal traffic records:", (is_anomaly == 0).sum())
print("Attack traffic records:", (is_anomaly == 1).sum())
print("Number of input features:", dataset.data.shape[1])


# Prepare network traffic features
X = dataset.data.copy()

# Convert byte strings into readable text
for col in X.select_dtypes(include=["object"]).columns:
    X[col] = X[col].apply(
        lambda value: value.decode("utf-8")
        if isinstance(value, bytes) else value
    )

# Identify categorical and numerical features
categorical_cols = ["protocol_type", "service", "flag"]
numeric_cols = [col for col in X.columns if col not in categorical_cols]

# Ensure numerical columns contain numbers
for col in numeric_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")

X[numeric_cols] = X[numeric_cols].fillna(0)

# ============================================
# STEP 17.4: CHECK FOR CONFLICTING LABELS
# ============================================

print("\n--- Conflicting Label Validation ---")

# Create fingerprints before removing duplicates
feature_hashes = pd.util.hash_pandas_object(
    X, index=False
)

# Associate each feature pattern with its label
label_audit = pd.DataFrame({
    "feature_hash": feature_hashes.to_numpy(),
    "attack_label": np.asarray(is_anomaly)
})

# Check whether identical features have different labels
label_counts = label_audit.groupby(
    "feature_hash"
)["attack_label"].nunique()

conflicting_hashes = label_counts[
    label_counts > 1
].index

conflicting_patterns = len(conflicting_hashes)

conflicting_records = label_audit[
    label_audit["feature_hash"].isin(conflicting_hashes)
].shape[0]

print(f"Conflicting feature patterns: {conflicting_patterns:,}")
print(f"Records involved in conflicts: {conflicting_records:,}")

if conflicting_patterns > 0:
    print("\nWarning: Identical features have different labels.")
else:
    print("\nNo conflicting labels detected.")

print("\nLabel validation completed!")

# ============================================
# STEP 17.3: REMOVE DUPLICATES BEFORE SPLITTING
# ============================================

print("\n--- Removing Duplicate Network Records ---")

original_count = len(X)

# Identify duplicate network feature records
keep_mask = ~X.duplicated(keep="first")

# Remove duplicate feature records and align labels
X = X.loc[keep_mask].copy()
is_anomaly = is_anomaly[keep_mask].copy()

removed_count = original_count - len(X)

print(f"Original records: {original_count:,}")
print(f"Duplicate records removed: {removed_count:,}")
print(f"Remaining unique records: {len(X):,}")

print("\nPreparing clean training and testing datasets...")


# Split data before fitting transformations
X_train, X_test, y_train, y_test = train_test_split(
    X,
    is_anomaly,
    test_size=0.25,
    random_state=SEED,
    stratify=is_anomaly
)

# Scale numerical values and encode categories
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), categorical_cols)
    ]
)

train_features = preprocessor.fit_transform(X_train).astype(np.float32)
test_features = preprocessor.transform(X_test).astype(np.float32)

print("\nData preparation complete!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Features after encoding:", train_features.shape[1])


# Step 10: Define the PyTorch neural network
import torch.nn as nn

class NetworkAnomalyNet(nn.Module):
    def __init__(self, input_features):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


# Create the model
model = NetworkAnomalyNet(train_features.shape[1])

# Test whether it can process five network records
sample_batch = torch.from_numpy(train_features[:5])

model.eval()
with torch.no_grad():
    sample_output = model(sample_batch)

print("\nPyTorch neural network created successfully!")
print("Input features:", train_features.shape[1])
print("Test output shape:", tuple(sample_output.shape))


# Step 11: Train the neural network
from torch.utils.data import TensorDataset, DataLoader

# Convert training data into PyTorch tensors
X_train_tensor = torch.from_numpy(train_features)
y_train_tensor = torch.tensor(
    np.asarray(y_train, dtype=np.float32)
).unsqueeze(1)

training_dataset = TensorDataset(
    X_train_tensor, y_train_tensor
)

train_loader = DataLoader(
    training_dataset,
    batch_size=512,
    shuffle=True
)

# Account for the small number of attack records
normal_count = (np.asarray(y_train) == 0).sum()
attack_count = (np.asarray(y_train) == 1).sum()

positive_weight = torch.tensor(
    [normal_count / attack_count],
    dtype=torch.float32
)

loss_function = nn.BCEWithLogitsLoss(
    pos_weight=positive_weight
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Train for five epochs
epochs = 5

print("\nStarting neural network training...")

model.train()

for epoch in range(epochs):
    total_loss = 0.0

    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()

        predictions = model(batch_X)
        loss = loss_function(predictions, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_X)

    average_loss = total_loss / len(training_dataset)

    print(
        f"Epoch {epoch + 1}/{epochs} "
        f"- Training Loss: {average_loss:.4f}"
    )

print("Neural network training completed!")


# Step 12: Evaluate the trained AI model
from sklearn.metrics import (
    confusion_matrix,
    average_precision_score
)

print("\nEvaluating AI on unseen network traffic...")

# Disable training mode and dropout
model.eval()

# Convert testing records into a PyTorch tensor
X_test_tensor = torch.from_numpy(test_features)

# Generate attack probabilities
with torch.no_grad():
    logits = model(X_test_tensor)
    attack_probabilities = torch.sigmoid(logits).numpy().flatten()

# Predict attack (1) when probability >= 0.5
predictions = (attack_probabilities >= 0.5).astype(int)

# Actual labels
actual_labels = np.asarray(y_test, dtype=int)

# Display precision, recall, F1, and accuracy
print("\n--- Classification Report ---")
print(
    classification_report(
        actual_labels,
        predictions,
        target_names=["Normal Traffic", "Attack Traffic"],
        digits=4,
        zero_division=0
    )
)

# Evaluate how well the model ranks attacks
auc = roc_auc_score(actual_labels, attack_probabilities)
ap = average_precision_score(actual_labels, attack_probabilities)

print(f"ROC-AUC Score: {auc:.4f}")
print(f"Average Precision: {ap:.4f}")

# Examine correct detections and mistakes
tn, fp, fn, tp = confusion_matrix(
    actual_labels, predictions
).ravel()

print("\n--- Detection Results ---")
print("Correctly identified normal traffic:", tn)
print("False alarms (normal flagged as attack):", fp)
print("Missed attacks:", fn)
print("Correctly detected attacks:", tp)

# ============================================
# STEP 13: MONTE CARLO DROPOUT UNCERTAINTY
# ============================================

print("\n--- Monte Carlo Dropout Uncertainty ---")

# Keep the model in evaluation mode, but enable dropout
model.eval()

for layer in model.modules():
    if isinstance(layer, torch.nn.Dropout):
        layer.train()

# Run 30 predictions with different dropout patterns
mc_predictions = []

with torch.no_grad():
    for _ in range(30):
        logits = model(X_test_tensor)
        probabilities = torch.sigmoid(logits).cpu().numpy().flatten()
        mc_predictions.append(probabilities)

mc_predictions = np.array(mc_predictions)

# Calculate prediction confidence and uncertainty
mc_mean = mc_predictions.mean(axis=0)
mc_std = mc_predictions.std(axis=0)

mc_p05 = np.percentile(mc_predictions, 5, axis=0)
mc_p95 = np.percentile(mc_predictions, 95, axis=0)

# Create a report for security analysts
mc_results = pd.DataFrame({
    "actual_label": actual_labels,
    "attack_probability": mc_mean,
    "uncertainty_std": mc_std,
    "probability_p05": mc_p05,
    "probability_p95": mc_p95
})

mc_results["predicted_attack"] = (
    mc_results["attack_probability"] >= 0.5
).astype(int)

# Save the uncertainty report
mc_results.to_csv("mc_dropout_alerts.csv", index=False)

# Show the 10 most uncertain predictions
print("\nTop 10 Most Uncertain Predictions:")
print(
    mc_results.sort_values(
        by="uncertainty_std",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nSaved: mc_dropout_alerts.csv")


# Step 13: Monte Carlo Dropout uncertainty estimation
print("\nEstimating prediction uncertainty...")

# Select high-risk records and records closest to the decision boundary
high_risk_indices = np.argsort(attack_probabilities)[-10:]
borderline_indices = np.argsort(
    np.abs(attack_probabilities - 0.5)
)[:10]

selected_indices = np.unique(
    np.concatenate([high_risk_indices, borderline_indices])
)

selected_X = X_test_tensor[selected_indices]

# Keep the model in evaluation mode,
# but enable Dropout to produce varied predictions
model.eval()

for layer in model.modules():
    if isinstance(layer, nn.Dropout):
        layer.train()

# Run 30 predictions per selected record
all_probabilities = []

with torch.no_grad():
    for _ in range(30):
        logits = model(selected_X)
        probabilities = torch.sigmoid(logits).squeeze(1)
        all_probabilities.append(probabilities.numpy())

all_probabilities = np.stack(all_probabilities)

# Estimate mean prediction and uncertainty
mean_probs = all_probabilities.mean(axis=0)
uncertainty_std = all_probabilities.std(axis=0)

# Summarize the stochastic prediction range
lower_bound = np.percentile(all_probabilities, 5, axis=0)
upper_bound = np.percentile(all_probabilities, 95, axis=0)

uncertainty_report = pd.DataFrame({
    "record_id": selected_indices,
    "actual_attack": actual_labels[selected_indices],
    "mean_attack_probability": mean_probs,
    "prediction_std": uncertainty_std,
    "prediction_p05": lower_bound,
    "prediction_p95": upper_bound
})

uncertainty_report = uncertainty_report.sort_values(
    "prediction_std", ascending=False
)

print("\n--- Uncertainty Analysis ---")
print(uncertainty_report.round(4).head(10).to_string(index=False))

uncertainty_report.to_csv(
    "mc_dropout_selected_alerts.csv", index=False
)


print("\nSaved uncertainty results to mc_dropout_selected_alerts.csv")


# ============================================
# STEP 14: SHAP EXPLAINABLE AI
# ============================================

print("\n--- SHAP Explainable AI Analysis ---")

# Disable dropout for consistent SHAP explanations
model.eval()


# Select samples for SHAP explanations
# Use a small background set for efficiency
shap_background = X_test_tensor[:100].detach()

# Explain the first 20 test records
shap_samples = X_test_tensor[:20].detach()

print(f"SHAP background records: {len(shap_background)}")
print(f"Records selected for explanation: {len(shap_samples)}")


# ============================================
# STEP 14.5: RUN SHAP DEEPEXPLAINER
# ============================================

print("\nInitializing SHAP DeepExplainer...")

# Keep dropout disabled for consistent explanations
model.eval()

# Create SHAP explainer using background traffic
explainer = shap.DeepExplainer(model, shap_background)

print("Calculating SHAP feature contributions...")

# Explain the selected network traffic records
shap_values = explainer.shap_values(shap_samples)

print("\nSHAP calculations completed!")

# Display the dimensions of the SHAP results
if isinstance(shap_values, list):
    print("SHAP output shapes:",
          [values.shape for values in shap_values])
else:
    print("SHAP output shape:", shap_values.shape)

print("Network traffic records explained:",
      len(shap_samples))

# ============================================
# STEP 14.6: IDENTIFY IMPORTANT FEATURES
# ============================================

print("\n--- Top 10 Most Influential Features ---")

# Convert SHAP output into a NumPy array
if isinstance(shap_values, list):
    feature_shap_values = np.asarray(shap_values[0])
else:
    feature_shap_values = np.asarray(shap_values)

# Remove the extra output dimension
feature_shap_values = feature_shap_values.reshape(
    len(shap_samples), -1
)

# Calculate average absolute SHAP contribution
feature_importance = np.abs(
    feature_shap_values
).mean(axis=0)

# Rank features from most to least influential
top_features = np.argsort(feature_importance)[::-1][:10]

# Display the top 10 features
for rank, feature_idx in enumerate(top_features, start=1):
    print(
        f"{rank}. Feature {feature_idx}: "
        f"Importance = {feature_importance[feature_idx]:.6f}"
    )

# ============================================
# STEP 14.7: MAP SHAP VALUES TO FEATURE NAMES
# ============================================

print("\n--- Top 10 Network Features by Name ---")

# Retrieve the actual encoded feature names
feature_names = preprocessor.get_feature_names_out()

# Verify that feature names match SHAP dimensions
assert len(feature_names) == feature_shap_values.shape[1], (
    "Feature name count does not match SHAP output!"
)

# Display names and their importance scores
for rank, feature_idx in enumerate(top_features, start=1):
    print(
        f"{rank}. {feature_names[feature_idx]} "
        f"(Feature {feature_idx}) | "
        f"SHAP Importance: "
        f"{feature_importance[feature_idx]:.6f}"
    )

# ============================================
# STEP 14.8: SHAP FEATURE IMPORTANCE CHART
# ============================================

import matplotlib.pyplot as plt

print("\n--- Creating SHAP Visualization ---")

# Display the top 10 features in ascending order
plot_indices = top_features[::-1]

# Get readable network feature names
plot_names = [
    feature_names[i].replace("num__", "").replace("cat__", "")
    for i in plot_indices
]

# Get the corresponding SHAP importance scores
plot_scores = feature_importance[plot_indices]

# Create a horizontal bar chart
fig, ax = plt.subplots(figsize=(12, 7))

ax.barh(plot_names, plot_scores)

ax.set_xlabel("Mean Absolute SHAP Value (Model Logit)")
ax.set_ylabel("Network Traffic Features")

ax.set_title(
    "Top 10 Network Features Influencing AI Predictions"
)

ax.grid(axis="x", linestyle="--", alpha=0.3)

# Adjust spacing so labels remain visible
fig.tight_layout()

# Save visualization
fig.savefig(
    "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("SHAP visualization saved successfully!")
print("File: shap_feature_importance.png")


# ============================================
# STEP 14.9: EXPLAIN A SUSPICIOUS CONNECTION
# ============================================

print("\n--- Individual Attack Explanation ---")

# Select the test record with the highest attack score
high_risk_index = int(np.argmax(attack_probabilities))

# Get its network features
high_risk_record = X_test_tensor[
    high_risk_index:high_risk_index + 1
]

# Disable dropout
model.eval()

# Calculate SHAP values for this specific record
individual_shap = explainer.shap_values(high_risk_record)

if isinstance(individual_shap, list):
    individual_shap = individual_shap[0]

individual_shap = np.asarray(individual_shap).reshape(-1)

assert len(individual_shap) == len(feature_names)

print(f"\nRecord ID: {high_risk_index}")
print(f"Actual Attack Label: {actual_labels[high_risk_index]}")
print(f"Predicted Attack Probability: {attack_probabilities[high_risk_index]:.4f}")

# Find features pushing the prediction toward attack
positive_indices = np.where(individual_shap > 0)[0]
positive_indices = positive_indices[
    np.argsort(individual_shap[positive_indices])[::-1]
][:5]

print("\nTop Features Increasing Attack Score:")

for idx in positive_indices:
    print(
        f"{feature_names[idx]}: "
        f"+{individual_shap[idx]:.4f}"
    )

# Find features pushing the prediction toward normal
negative_indices = np.where(individual_shap < 0)[0]
negative_indices = negative_indices[
    np.argsort(individual_shap[negative_indices])
][:5]

print("\nTop Features Decreasing Attack Score:")

for idx in negative_indices:
    print(
        f"{feature_names[idx]}: "
        f"{individual_shap[idx]:.4f}"
    )

# ============================================
# STEP 14.10: INDIVIDUAL SHAP EXPLANATION CHART
# ============================================

print("\n--- Creating Individual SHAP Chart ---")

# Combine the strongest positive and negative features
selected_indices = np.concatenate([
    positive_indices,
    negative_indices
])

# Sort by SHAP contribution
selected_indices = selected_indices[
    np.argsort(individual_shap[selected_indices])
]

# Get readable feature names
chart_names = [
    feature_names[i].replace("num__", "").replace("cat__", "")
    for i in selected_indices
]

# Get SHAP values
chart_values = individual_shap[selected_indices]

# Red = toward attack, blue = toward normal
chart_colors = [
    "tab:red" if value > 0 else "tab:blue"
    for value in chart_values
]

# Create chart
fig, ax = plt.subplots(figsize=(12, 7))

ax.barh(
    chart_names,
    chart_values,
    color=chart_colors
)

ax.axvline(0, color="black", linewidth=1)

ax.set_xlabel("SHAP Contribution to Attack Logit")
ax.set_ylabel("Network Traffic Features")

ax.set_title(
    f"SHAP Explanation for Network Record {high_risk_index}"
)

ax.grid(axis="x", linestyle="--", alpha=0.3)

fig.tight_layout()

# Save the visualization
fig.savefig(
    "shap_individual_attack.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Individual SHAP chart saved successfully!")
print("File: shap_individual_attack.png")


# ============================================
# STEP 15.1: SECURITY ALERT PRIORITIZATION
# ============================================

print("\n--- Security Alert Triage ---")

# Use the full-dataset Monte Carlo Dropout results
triage_df = mc_results.copy()

# Preserve original test record positions
triage_df.insert(
    0, "record_id", np.arange(len(triage_df))
)

# Identify strong, stable attack predictions
high_priority = (
    (triage_df["attack_probability"] >= 0.90) &
    (triage_df["probability_p05"] >= 0.80)
)

# Identify attacks and predictions requiring review
review_needed = (
    (triage_df["attack_probability"] >= 0.50) |
    (triage_df["uncertainty_std"] >= 0.10) |
    (triage_df["attack_probability"].between(0.40, 0.60))
)

# Assign alert priorities
triage_df["priority"] = np.select(
    [high_priority, review_needed],
    ["P1 - High", "P2 - Review"],
    default="Monitor"
)

# Show priority distribution
print("\nAlert Priority Counts:")
print(triage_df["priority"].value_counts())

# Extract investigation candidates
alerts = triage_df[
    triage_df["priority"] != "Monitor"
].copy()

# Sort higher-priority alerts first
alerts["priority_rank"] = alerts["priority"].map({
    "P1 - High": 1,
    "P2 - Review": 2
})

alerts = alerts.sort_values(
    ["priority_rank", "attack_probability"],
    ascending=[True, False]
)

alerts = alerts.drop(columns=["priority_rank"])

# Save report
alerts.to_csv(
    "security_alert_triage.csv",
    index=False
)

print("\nTop 10 Security Alerts:")
print(alerts.head(10).to_string(index=False))

print("\nSaved: security_alert_triage.csv")


# ============================================
# STEP 15.2: SOC ANALYST ALERT DETAILS
# ============================================

print("\n--- SOC Analyst Alert Report ---")

# Explain which rules triggered each alert
def explain_priority(row):
    reasons = []

    if (
        row["attack_probability"] >= 0.90
        and row["probability_p05"] >= 0.80
    ):
        reasons.append("High and stable attack prediction")
    elif row["attack_probability"] >= 0.50:
        reasons.append("Model predicts an attack")

    if row["uncertainty_std"] >= 0.10:
        reasons.append("High prediction uncertainty")

    if 0.40 <= row["attack_probability"] <= 0.60:
        reasons.append("Near classification threshold")

    return "; ".join(reasons)


# Provide suggested analyst investigation actions
def recommend_action(row):
    if row["priority"] == "P1 - High":
        return "Review network flows and security logs promptly"

    if row["uncertainty_std"] >= 0.10:
        return "Manual review of uncertain prediction"

    return "Validate suspicious traffic against normal baseline"


# Add useful analyst information
alerts["triage_reason"] = alerts.apply(
    explain_priority, axis=1
)

alerts["recommended_action"] = alerts.apply(
    recommend_action, axis=1
)

# Update the existing alert report
alerts.to_csv(
    "security_alert_triage.csv",
    index=False
)

# Display alert counts
print("\nAlert Priority Summary:")
print(triage_df["priority"].value_counts())

# Display examples needing review
print("\nSample P2 Alerts:")
review_alerts = alerts[
    alerts["priority"] == "P2 - Review"
]

print(
    review_alerts.head(5)[
        [
            "record_id",
            "attack_probability",
            "uncertainty_std",
            "priority",
            "triage_reason",
            "recommended_action"
        ]
    ].to_string(index=False)
)

print("\nSOC analyst report updated successfully!")


# ============================================
# STEP 15.3: SOC ALERT PRIORITY VISUALIZATION
# ============================================

print("\n--- Creating SOC Alert Priority Chart ---")

# Count network records by priority
priority_order = ["P1 - High", "P2 - Review", "Monitor"]

priority_counts = (
    triage_df["priority"]
    .value_counts()
    .reindex(priority_order, fill_value=0)
)

# Create chart with two views
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

colors = ["#d62728", "#ff7f0e", "#7f7f7f"]

# Chart 1: All network records
axes[0].bar(
    priority_order,
    priority_counts.values,
    color=colors
)

axes[0].set_title("All Network Records")
axes[0].set_ylabel("Number of Records")

# Chart 2: Alerts requiring investigation
alert_counts = priority_counts.iloc[:2]

axes[1].bar(
    alert_counts.index,
    alert_counts.values,
    color=colors[:2]
)

axes[1].set_title("Alerts Requiring Investigation")
axes[1].set_ylabel("Number of Alerts")

# Add numerical labels above bars
for ax in axes:
    for bar in ax.patches:
        height = bar.get_height()
        ax.annotate(
            f"{int(height):,}",
            (bar.get_x() + bar.get_width() / 2, height),
            ha="center",
            va="bottom",
            xytext=(0, 4),
            textcoords="offset points"
        )

    ax.set_ylim(
        0,
        max(bar.get_height() for bar in ax.patches) * 1.15
    )
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

fig.suptitle("AI Network Anomaly Detection - SOC Alert Summary")

fig.tight_layout()

# Save the visualization
fig.savefig(
    "security_alert_priority_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("SOC alert visualization saved successfully!")
print("File: security_alert_priority_summary.png")


# ============================================
# STEP 17.1: CHECK TRAIN/TEST DATA OVERLAP
# ============================================

print("\n--- Training and Testing Data Leakage Check ---")

# Create fingerprints of processed network records
train_hashes = pd.util.hash_pandas_object(
    pd.DataFrame(train_features),
    index=False
)

test_hashes = pd.util.hash_pandas_object(
    pd.DataFrame(test_features),
    index=False
)

# Check for identical records across both datasets
overlap = test_hashes.isin(set(train_hashes))

overlap_count = int(overlap.sum())
overlap_percentage = overlap.mean() * 100

print(f"Training records: {len(train_features):,}")
print(f"Testing records: {len(test_features):,}")
print(f"Test records also found in training: {overlap_count:,}")
print(f"Test overlap percentage: {overlap_percentage:.2f}%")

if overlap_count > 0:
    print("\nWarning: Duplicate records exist across datasets.")
    print("Reported test performance may be overly optimistic.")
else:
    print("\nNo exact duplicate feature records detected.")


# ============================================
# STEP 17.2: EVALUATE NON-OVERLAPPING TEST DATA
# ============================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("\n--- Non-Overlapping Test Evaluation ---")

# Keep only test records not duplicated in training
unique_test_mask = ~overlap.to_numpy()

# Extract original predictions and labels
unique_actual = actual_labels[unique_test_mask]
unique_predictions = predictions[unique_test_mask]

print(f"Original test records: {len(actual_labels):,}")
print(f"Non-overlapping test records: {len(unique_actual):,}")

# Compare original and non-overlapping performance
for name, y_true, y_pred in [
    ("Original Test Set", actual_labels, predictions),
    ("Non-Overlapping Test Set", unique_actual, unique_predictions)
]:
    print(f"\n--- {name} ---")

    print(
        f"Accuracy: {accuracy_score(y_true, y_pred):.4%}"
    )

    print(
        f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4%}"
    )

    print(
        f"Recall: {recall_score(y_true, y_pred, zero_division=0):.4%}"
    )

    print(
        f"F1-Score: {f1_score(y_true, y_pred, zero_division=0):.4%}"
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"Correctly Detected Attacks: {tp}")

print("\nNon-overlapping evaluation completed!")



# ============================================
# STEP 17.5: SAVE FINAL VALIDATION METRICS
# ============================================

print("\n--- Saving Final Validation Summary ---")

validation_summary = pd.DataFrame([{
    "training_records": len(train_features),
    "testing_records": len(test_features),
    "duplicates_removed": removed_count,
    "conflicting_feature_patterns": conflicting_patterns,
    "train_test_overlap": overlap_count,
    "accuracy": accuracy_score(actual_labels, predictions),
    "precision": precision_score(
        actual_labels, predictions, zero_division=0
    ),
    "recall": recall_score(
        actual_labels, predictions, zero_division=0
    ),
    "f1_score": f1_score(
        actual_labels, predictions, zero_division=0
    )
}])

validation_summary.to_csv(
    "final_validation_metrics.csv",
    index=False
)

print(validation_summary.to_string(index=False))
print("\nSaved: final_validation_metrics.csv")
