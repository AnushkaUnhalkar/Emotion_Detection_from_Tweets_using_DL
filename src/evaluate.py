from sklearn.metrics import multilabel_confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def plot_multilabel_cm(y_true, y_pred, labels):
    cms = multilabel_confusion_matrix(y_true, y_pred)

    for i, label in enumerate(labels):
        plt.figure(figsize=(4,3))
        sns.heatmap(
            cms[i],
            annot=True,
            fmt="d",
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"]
        )
        plt.title(f"Confusion Matrix: {label}")
        plt.xlabel("Prediction")
        plt.ylabel("Ground Truth")
        plt.show()
