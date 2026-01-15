import matplotlib.pyplot as plt

def visualize_attention(tokens, weights):
    plt.figure(figsize=(10,2))
    plt.bar(tokens, weights)
    plt.xticks(rotation=45)
    plt.title("Attention Weights")
    plt.tight_layout()
    plt.show()
