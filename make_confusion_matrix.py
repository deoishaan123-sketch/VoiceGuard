import json
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

path = Path(r"experiments\aasist_l_finetune\short_voiced_audio_policy_runs\short_voiced_audio_policy_dev_20260922T140710Z\T1.5\utterance_results.jsonl")
threshold = 0.9872148791

y_true = []
y_pred = []

with path.open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if not r["eligible"] or not r["scored"]:
            continue

        y_true.append(1 if r["ground_truth_label"] == "spoof" else 0)
        y_pred.append(1 if r["spoof_probability"] >= threshold else 0)

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

print("Eligible/scored:", len(y_true))
print("TN:", cm[0, 0])
print("FP:", cm[0, 1])
print("FN:", cm[1, 0])
print("TP:", cm[1, 1])

fig, ax = plt.subplots(figsize=(7, 6))
ax.imshow(cm)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Bonafide", "Spoof"])
ax.set_yticklabels(["Bonafide", "Spoof"])
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
ax.set_title("VoiceGuard AASIST-L - T1.5 Confusion Matrix")

for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16)

plt.tight_layout()
out = path.parent / "T1.5_confusion_matrix.png"
plt.savefig(out, dpi=200)
print("Saved:", out)
