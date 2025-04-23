from classifier import Classifier, gen_conv_block, gen_dense_block, SaveBestMetCallback
# Use the TFRecord version from gen_full_dataset
from gen_full_dataset import get_datasets
from tf_keras import layers, models, optimizers, losses, metrics, regularizers
import tensorflow as tf
import time
from jutils import ColorPrinter, Colors
import json
import os
import pathlib


printer = ColorPrinter(color=Colors.BLUE)



# Load datasets (these are unbatched from get_datasets using TFRecords)
start = time.perf_counter()
train, val, test, spec, info = get_datasets()
end_dataloading = time.perf_counter()
printer.print(f"Dataset loading time: {end_dataloading - start:.2f} seconds")
if train is None:
    printer.print("Failed to load datasets. Exiting.")
    exit()

# Ensure spec is correctly unpacked if it's a tuple
if isinstance(spec, tuple):
    input_shape = spec[0].shape # Spectrogram shape is the first element
else:
    # Handle cases where spec might not be a tuple (though it should be)
    # This might indicate an issue in how the spec was saved/loaded
    printer.print(f"Warning: Unexpected element_spec format: {spec}")
    # Attempt to get shape assuming it's a TensorSpec directly (less robust)
    try:
        input_shape = spec.shape
    except AttributeError:
        printer.print("Error: Cannot determine input shape from element_spec.")
        exit()

# printer.print(f"Input shape for model: {input_shape}")
# printer.print(f"Train element spec: {train.element_spec}")
# printer.print(f"Validation element spec: {val.element_spec}")

P_DROP = 0.1
L2 = 1e-5
BATCH_SIZE = 64
VAL_BATCH_SIZE = 10102 # Entire Dataset
LEARNING_RATE = 5e-4
EPOCHS = 50
MODEL_NAME = 'gradual'

def gen_backbone():
    x = layers.Input(shape=input_shape)
    y = x
    # Input is 1 channel
    # Use base 2D Conv to generate 32 channels
    # Bigger kernel over time vs freq
    y = gen_conv_block( 
        conv=layers.Conv2D(
            filters=32,
            kernel_size=(5,7),
            padding='same',
            kernel_regularizer=regularizers.l2(L2),
        ),
        pool=layers.MaxPooling2D((2, 2)),
        p_drop=P_DROP,
    )(y)

    # Only stride or pooling, not both
    # Use 32 channels to eliminate 1x1
    y = gen_conv_block(
        conv=layers.SeparableConv2D(
            filters=32,
            kernel_size=5,
            #strides=(2,2),
            padding='same',
            kernel_regularizer=regularizers.l2(L2),
        ),
        pool=layers.MaxPooling2D((2, 2)),
        p_drop=P_DROP,
    )(y)
    
    # Grouped Conv after Separable to gradually collect information
    y = gen_conv_block(
        conv=layers.Conv2D(
            filters=64,
            kernel_size=5,
            groups=8,
            padding='same',
            kernel_regularizer=regularizers.l2(L2),
        ),
        #pool=layers.MaxPooling2D((2, 2)),
        p_drop=P_DROP,
    )(y)
    
    # Base conv to collect information
    y = gen_conv_block(
        conv=layers.Conv2D(
            filters=32,
            kernel_size=5,
            strides=(2,2),
            padding='same',
            kernel_regularizer=regularizers.l2(L2), # Add L2 regularization
        ),
        p_drop=P_DROP,
        #pool=layers.MaxPooling2D((2, 2)),
    )(y)
    
    y = gen_conv_block(
        conv=layers.SeparableConv2D(
            filters=64,
            kernel_size=5,
            padding='same',
            kernel_regularizer=regularizers.l2(L2), # Add L2 regularization
        ),
        p_drop=P_DROP,
        #pool=layers.MaxPooling2D((2, 2)),
    )(y)
    
    y = gen_conv_block(
        conv=layers.Conv2D(
            filters=64,
            kernel_size=5,
            groups=8,
            padding='same',
            kernel_regularizer=regularizers.l2(L2),
        ),
        #pool=layers.MaxPooling2D((2, 2)),
        p_drop=P_DROP,
    )(y)

    # Base conv to collect information
    y = gen_conv_block(
        conv=layers.Conv2D(
            filters=32,
            kernel_size=5,
            strides=(2,2),
            padding='same',
            kernel_regularizer=regularizers.l2(L2), # Add L2 regularization
        ),
        p_drop=P_DROP,
        #pool=layers.MaxPooling2D((2, 2)),
    )(y)

    y = layers.GlobalAveragePooling2D()(y)
    return models.Model(inputs=x, outputs=y, name='Backbone')

def gen_head(in_shape):
    x = layers.Input(in_shape)
    y = x
    y = gen_dense_block(
        dense=layers.Dense(
            units = 64,
            kernel_regularizer=regularizers.l2(L2),
        ),
        p_drop=P_DROP,
    )(y)
    y = layers.Dense(12)(y) # Assuming 12 output classes based on info or label_list
    return models.Model(inputs=x, outputs=y, name='Head')
backbone = gen_backbone()
head = gen_head(backbone.output_shape[1:]) # Use the output shape of the backbone
model = Classifier(
    backbone=backbone,
    head=head,
    model_name=MODEL_NAME,
    loss=losses.SparseCategoricalCrossentropy(from_logits=True),
    # Use Accuracy instance or string 'accuracy'
    metrics=[metrics.SparseCategoricalAccuracy(name='accuracy')],
    optimizer = optimizers.AdamW(
        learning_rate=LEARNING_RATE,
        #weight_decay=L2,
    ),
)

# Batch the datasets, assigning the result back
# Caching and prefetching are now handled in load_datasets
train = train.batch(BATCH_SIZE)
val = val.batch(VAL_BATCH_SIZE)


end_setup = time.perf_counter()
printer.print(f"Model setup time: {end_setup - end_dataloading:.2f} seconds")
printer.print(f"Total Setup time: {end_setup - start:.2f} seconds")
model.model.summary(expand_nested=True)
hist = model.fit(
    fit_kwargs={
        'x': train,
        'validation_data': val,
        'epochs': EPOCHS,
        'use_multiprocessing': True,
        'workers': 16,
        'verbose': 2,
        'max_queue_size': 64,
    },
    callback_kwargs={
        'save_dir': 'training/checkpoints',
        'reset_best_met': True, # Reset best metric for new training
    }
)

history = hist.history
# Define the directory where model artifacts are saved
save_subdir = os.path.join('training/checkpoints', MODEL_NAME)
# Ensure the directory exists (though the callback should have created it)
pathlib.Path(save_subdir).mkdir(parents=True, exist_ok=True)
# Define the full path for the history file
history_path = os.path.join(save_subdir, 'history.json')
with open(history_path, 'w') as f:
    json.dump(history, f, indent=4)
printer.print(f"Training history saved to {history_path}")




# Optional: Evaluate on test set after training
if test is not None:
    printer.print("\nEvaluating on test set...")
    # Prefetching for test set is still useful here if not done in load_datasets
    # If test_ds.cache().prefetch() was added in load_datasets, this can be removed too.
    # Assuming test_ds.prefetch() was added in load_datasets:
    test = test.batch(VAL_BATCH_SIZE)
    test_loss, test_acc = model.evaluate(test)
    printer.print(f"Test Loss: {test_loss}, Test Accuracy: {test_acc}")




