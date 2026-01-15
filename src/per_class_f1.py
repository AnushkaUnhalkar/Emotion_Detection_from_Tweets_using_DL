from sklearn.metrics import classification_report

def per_class_f1(y_true, y_pred, labels):
    report = classification_report(
        y_true, y_pred, target_names=labels, output_dict=True
    )

    for label in labels:
        print(f"{label} F1-score:", report[label]["f1-score"])
