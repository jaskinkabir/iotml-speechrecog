import matplotlib.pyplot as plt
import json
import os
import pathlib
import numpy as np

def plot_history(
    title: str,
    path: str,
    metrics: list[str],
):
    """
    Plot the training history of a model.

    Args:
        title (str): Title of the plot.
        path (str): Path to the JSON file containing the training history.
        metrics (list[str]): List of metrics to plot.

    Returns:
        None
    """
    # Load the training history from the JSON file
    with open(path, 'r') as f:
        history = json.load(f)

    # Create a directory for saving plots if it doesn't exist
    pathlib.Path('plots').mkdir(parents=True, exist_ok=True)

    # Plot each metric
    for metric in metrics:
        plt.figure()
        plt.plot( history[metric], label='Train')
        plt.plot(history[f'val_{metric}'], label='Validation')
        plt.title(f'{title} - {metric}')
        plt.xlabel('Epoch')
        plt.ylabel(metric)
        plt.legend()
        plt.grid()
        plt.savefig(f'plots/{title}_{metric}.png')
        plt.close()
    print(f"Plot saved in 'plots' directory.")

plot_history(
    title = 'GWAP',
    path = 'checkpoints/gwap-large/history.json',
    metrics = [
        'accuracy',
    ]
)

plot_history(
    title = 'GWAP',
    path = 'checkpoints/gwap-large/history.json',
    metrics = [
        'loss',
    ]
)

plot_history(
    title = 'GWeP',
    path = 'checkpoints/gwap-large-nosm/history.json',
    metrics = [
        'accuracy',
    ]
)

plot_history(
    title = 'GWeP',
    path = 'checkpoints/gwap-large-nosm/history.json',
    metrics = [
        'loss',
    ]
)

plot_history(
    title = 'Transfer CV',
    path = 'checkpoints/gwap-large-nosm-cv/history.json',
    metrics = [
        'accuracy'
    ]
)

