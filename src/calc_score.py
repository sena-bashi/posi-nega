import json
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

def extract_label(path):
    with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            raw_labels = list(data.values())

    labels = []
    for label in raw_labels:
        if label == "pos":
            labels.append(1)
        elif label == "neg":
            labels.append(0)
        else:
            raise ValueError("想定されていない値です。")

    return labels

def calc_scores(true_labels, pred_labels):
    cm = confusion_matrix(true_labels, pred_labels, labels=[1, 0])
    print(cm)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[1, 0])
    disp.plot(cmap="Blues")
    plt.show

    print(classification_report(true_labels, pred_labels))

if __name__ == "__main__":
    true_labels = extract_label("data/posts.json")
    rule_pred_labels = extract_label("output/result_by_rule.json")
    llm_pred_labels = extract_label("output/result_by_llm.json")
    llm2_pred_labels = extract_label("output/result_by_llm_v2.json")

    print("\nRule-based")
    calc_scores(true_labels, rule_pred_labels)

    print("\nQwen2.5-1.5B-Instruct")
    calc_scores(true_labels, llm_pred_labels)

    print("\nQwen2.5-0.5B-Instruct")
    calc_scores(true_labels, llm2_pred_labels)