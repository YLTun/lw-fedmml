import json
import pickle
import matplotlib.pyplot as plt
import numpy as np

from contextlib import contextmanager
from torchvision.transforms import functional as TF
from torchmetrics.classification import (
    MulticlassAccuracy,
    MultilabelAccuracy,
    MulticlassF1Score,
    MultilabelF1Score,
    MulticlassPrecision,
    MultilabelPrecision,
    MulticlassRecall,
    MultilabelRecall,
)


# Util for saving objects in pickle format.
def save_pickle(file_path, obj):
    with open(file_path, 'wb') as f:
        pickle.dump(obj, f)


# Util for loading objects from pickle format.
def load_pickle(file_path):
    with open(file_path, 'rb') as f:
        obj = pickle.load(f)
    return obj


def print_separator(text='', seperator_length=20, seperator='='):
    print('\n', seperator*seperator_length + ' ' + text + ' ' + seperator*seperator_length + '\n')


def timeformat(total_seconds):

    total_seconds = int(total_seconds)

    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = (total_seconds % 3600) % 60

    formatted_time = str(hours).zfill(2) + ':' + str(minutes).zfill(2) + ':' + str(seconds).zfill(2)
    return formatted_time


# Helper for computing metrics at each epoch.
class MeanMetric():

    def __init__(self):
        self.total = np.float32(0)
        self.count = np.float32(0)

    def update_state(self, value):
        self.total += value
        self.count += 1

    def result(self):
        if self.count > 0:
            return self.total / self.count
        else:
            return np.nan

    def reset_state(self):
        self.total = np.float32(0)
        self.count = np.float32(0)


# Plotting settings
LOSS_PLOT_CONFIG = {
    'figsize' : (8, 6),
    'attributes': ('train_loss', 'valid_loss'),
    'labels': ('train', 'valid'),
    'title': 'Loss',
    'xlabel': 'rounds',
    'ylabel': 'loss',
    'save_dir': None,
    'show_img': False,
    'x_axis_data': None
}

ACC_PLOT_CONFIG = {
    'figsize' : (8, 6),
    'attributes': ['train_acc', 'valid_acc'],
    'labels': ['train', 'valid'],
    'title': 'Accuracy',
    'xlabel': 'rounds',
    'ylabel': 'accuracy',
    'save_dir': None,
    'show_img': False,
    'x_axis_data': None
}

# For plotting model history.
def save_history_plot(history_log, plot_config):

    plt.figure(figsize=plot_config['figsize'])
    for attribute, label in zip(plot_config['attributes'], plot_config['labels']):
        plt.plot(history_log[attribute], label=label)
    plt.title(plot_config['title'])
    plt.xlabel(plot_config['xlabel'])
    plt.ylabel(plot_config['ylabel'])
    plt.grid(True, linestyle='-.')
    plt.legend()

    if plot_config['save_dir'] != None:
        plt.savefig(plot_config['save_dir'], dpi=300, bbox_inches='tight')
    if plot_config['show_img']:
        plt.show()

    plt.close('all')


def save_plot(data_list, plot_config):
    plt.figure(figsize=plot_config['figsize'])

    if plot_config['x_axis_data'] is not None:
        for x_data, y_data, label in zip(plot_config['x_axis_data'], data_list, plot_config['labels']):
            plt.plot(x_data, y_data, label=label)
    else:
        for data, label in zip(data_list, plot_config['labels']):
            plt.plot(data, label=label)
    plt.title(plot_config['title'])
    plt.xlabel(plot_config['xlabel'])
    plt.ylabel(plot_config['ylabel'])
    plt.grid(True, linestyle='-.')
    plt.legend()

    if plot_config['save_dir'] is not None:
        plt.savefig(plot_config['save_dir'], dpi=300, bbox_inches='tight')
    if plot_config['show_img']:
        plt.show()

    plt.close('all')


# Helpers for logging model performance.
def get_performance_loggers(metric_keys = {'train_loss', 'train_acc', 'valid_loss', 'valid_acc'}):
    performance_dict, performance_log = dict(), dict()
    for key in metric_keys:
        performance_dict[key] = MeanMetric()
        performance_log[key] = list()
    return performance_dict, performance_log


def save_notes(file_path, notes):
    with open(file_path, 'w') as f:
        f.write(notes)




def show_img_tensor(img_tensor, save_path=None, dpi=1200):
    img_tensor = img_tensor.cpu()
    img = TF.to_pil_image(img_tensor.add(1).div(2).clamp(0, 1))
    plt.axis('off')
    plt.imshow(img)
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.show()


# Utilities
@contextmanager
def train_mode(model, mode=True):
    """A context manager that places a model into training mode and restores
    the previous mode on exit."""
    modes = [module.training for module in model.modules()]
    try:
        yield model.train(mode)
    finally:
        for i, module in enumerate(model.modules()):
            module.training = modes[i]


def eval_mode(model):
    """A context manager that places a model into evaluation mode and restores
    the previous mode on exit."""
    return train_mode(model, False)


def save_dict_json(file_path, note_dict):
    with open(file_path, 'w') as f:
            f.write(json.dumps(note_dict))


# Compute accuracy.
def compute_accuracy(label, label_pred, is_multilabel=False):

    device = label.device
    num_classes = label_pred.shape[-1]

    if not is_multilabel:
        accuracy_metric = MulticlassAccuracy(num_classes=num_classes, average='micro').to(device)  # Average needs to be micro.
    elif is_multilabel:
        accuracy_metric = MultilabelAccuracy(num_labels=num_classes, average='micro').to(device)  # Average needs to be micro.

    accuracy = accuracy_metric(label_pred, label)
    accuracy = accuracy.item()
    return accuracy


# Using torchmetrics.
def compute_precision_recall_f1(label, label_pred, is_multilabel=False, average='macro'):

    device = label.device
    num_classes = label_pred.shape[-1]

    if not is_multilabel:
        f1_metric = MulticlassF1Score(num_classes=num_classes, average=average).to(device)
        precision_metric = MulticlassPrecision(num_classes=num_classes, average=average).to(device)
        recall_metric = MulticlassRecall(num_classes=num_classes, average=average).to(device)
    elif is_multilabel:
        f1_metric = MultilabelF1Score(num_labels=num_classes, average=average).to(device)
        precision_metric = MultilabelPrecision(num_labels=num_classes, average=average).to(device)
        recall_metric = MultilabelRecall(num_labels=num_classes, average=average).to(device)

    f1 = f1_metric(label_pred, label)
    f1 = f1.item()

    precision = precision_metric(label_pred, label)
    precision = precision.item()

    recall = recall_metric(label_pred, label)
    recall = recall.item()

    return precision, recall, f1
