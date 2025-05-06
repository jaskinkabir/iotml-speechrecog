import os
import json
import matplotlib.pyplot as plt

base_name = '_class_counts.json'
train_name = 'train' + base_name
val_name = 'val' + base_name
test_name = 'test' + base_name
train_path = os.path.join('data', 'combined', train_name)
val_path = os.path.join('data', 'combined', val_name)
test_path = os.path.join('data', 'combined', test_name)
def load_json(path):
    with open(path, 'r') as f:
        data = json.load(f)
    return data

train_data = load_json(train_path)
val_data = load_json(val_path)
test_data = load_json(test_path)

label_dict = {
    "0" : 'Firefox',
    "1" : "Zero",
    "2" : "Unknown",
    "3" : "Silence",
}

def plot_histogram(data, title, xlabel, ylabel, save_path):
    # use label_dict to map the keys to labels
    labels = [label_dict.get(str(key), str(key)) for key in data.keys()]
    counts = list(data.values())
    plt.figure(figsize=(10, 6))
    plt.bar(labels, counts, color=(20/255, 64/255, 72/255))
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    
    

plot_histogram(
    train_data,
    title='Train Class Distribution',
    xlabel='Classes',
    ylabel='Counts',
    save_path=os.path.join('plots', 'train_histogram.png')
)
plot_histogram(
    val_data,
    title='Validation Class Distribution',
    xlabel='Classes',
    ylabel='Counts',
    save_path=os.path.join('plots', 'val_histogram.png')
)
plot_histogram(
    test_data,
    title='Test Class Distribution',
    xlabel='Classes',
    ylabel='Counts',
    save_path=os.path.join('plots', 'test_histogram.png')
)
