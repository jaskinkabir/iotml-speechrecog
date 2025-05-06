import matplotlib.pyplot as plt
import numpy as np
import os
from jlib.jutils import ColorPrinter, Colors
import json

def get_history(model_name):
    path = os.path.join('checkpoints', model_name, f'history.json')
    with open(path, 'r') as f:
        history = json.load(f)
    return history


gap_hist = get_history('gap-sc')
gwap_hist = get_history('gwap-sc')
gwep_hist = get_history('gwep-sc')

# Loss

gap_loss = gap_hist['loss'][:50]
gap_val_loss = gap_hist['val_loss'][:50]
gwap_loss = gwap_hist['loss'][:50]
gwap_val_loss = gwap_hist['val_loss'][:50]
gwep_loss = gwep_hist['loss'][:50]
gwep_val_loss = gwep_hist['val_loss'][:50]

# Accuracy
gap_acc = gap_hist['accuracy'][:50]
gap_val_acc = gap_hist['val_accuracy'][:50]
gwap_acc = gwap_hist['accuracy'][:50]
gwap_val_acc = gwap_hist['val_accuracy'][:50]
gwep_acc = gwep_hist['accuracy'][:50]
gwep_val_acc = gwep_hist['val_accuracy'][:50]

fig, axs = plt.subplots(1, 2, figsize=(12, 8))
axs[0].plot(gap_loss, label='GAP loss', color=(184/255, 20/255, 20/255))
axs[0].plot(gap_val_loss, label='GAP val loss', color=(230/255, 97/255, 8/255))
axs[0].plot(gwap_loss, label='GWAP loss', color=(20/255, 64/255, 72/255))
axs[0].plot(gwap_val_loss, label='GWAP val loss', color=(25/255, 148/255, 170/255))
axs[0].plot(gwep_loss, label='GWeP loss', color=(7/255, 88/255, 20/255))
axs[0].plot(gwep_val_loss, label='GWeP val loss', color=(14/255, 203/255, 44/255))
axs[0].set_title('Loss')
axs[0].set_xlabel('Epochs')
axs[0].set_ylabel('Loss')
axs[0].legend()
axs[0].grid()
axs[1].plot(gap_acc, label='GAP acc', color=(184/255, 20/255, 20/255))
axs[1].plot(gap_val_acc, label='GAP val acc', color=(230/255, 97/255, 8/255))
axs[1].plot(gwap_acc, label='GWAP acc', color=(20/255, 64/255, 72/255))
axs[1].plot(gwap_val_acc, label='GWAP val acc', color=(25/255, 148/255, 170/255))
axs[1].plot(gwep_acc, label='GWeP acc', color=(7/255, 88/255, 20/255))
axs[1].plot(gwep_val_acc, label='GWeP val acc', color=(14/255, 203/255, 44/255))
axs[1].set_title('Accuracy')
axs[1].set_xlabel('Epochs')
axs[1].set_ylabel('Accuracy')
axs[1].legend()
axs[1].grid()
fig.suptitle('Loss and Accuracy for GAP, GWAP, and GWeP')
plt.tight_layout()
plt.savefig('plots/gwap_loss_acc.png')
exit()
gwep_cv_hist = get_history('gwep-cv')

gwep_cv_loss = gwep_cv_hist['loss'][:50]
gwep_cv_val_loss = gwep_cv_hist['val_loss'][:50]
gwep_cv_compr = gwep_cv_hist['compr'][:50]
gwep_cv_val_compr = gwep_cv_hist['val_compr'][:50]

fig, axs = plt.subplots(1, 2, figsize=(12, 8))
axs[0].plot(gwep_cv_loss, label='Loss')
axs[0].plot(gwep_cv_val_loss, label='Val Loss')
axs[0].set_title('Loss')
axs[0].set_xlabel('Epochs')
axs[0].set_ylabel('Loss')
axs[0].legend()
axs[0].grid()
axs[1].plot(gwep_cv_compr, label='CPR')
axs[1].plot(gwep_cv_val_compr, label='Val CPR')
axs[1].set_title('Combined Positive Rate')
axs[1].set_xlabel('Epochs')
axs[1].set_ylabel('CPR')
axs[1].legend()
axs[1].grid()
fig.suptitle('Loss and CPR for GWeP-CV')
plt.tight_layout()
plt.savefig('plots/gwep_cv_loss_compr.png')

