from jlib.jutils import ColorPrinter, Colors
import tf_keras
from tf_keras import layers, models, optimizers, losses, metrics, regularizers

from jlib.classifier import TransferableModel, gen_conv_block, gen_dense_block
from jlib.gen_full_dataset import get_datasets
import time
from jlib.jutils import ColorPrinter, Colors
from jlib.gwap import softmax_constraint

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

P_DROP = 0.15
L2 = 1e-5
BATCH_SIZE = 64
VAL_BATCH_SIZE = 10102 # Entire Dataset
LEARNING_RATE = 5e-4
EPOCHS = 150
MODEL_NAME = 'gwap-large'

def gen_backbone():
    x = layers.Input(shape=input_shape)
    y = x
    # Input is 1 channel
    # Use base 2D Conv to generate 32 channels
    # Bigger kernel over time vs freq
    y = gen_conv_block(  #Conv0
        conv=layers.Conv2D(
            filters=32,
            kernel_size=(5,7),
            padding='same',
            kernel_regularizer=regularizers.l2(L2),
            name = "Conv0"
        ),
        #pool=layers.MaxPooling2D((2, 2)),
        p_drop=P_DROP,
    )(y)

    # Only stride or pooling, not both
    # Use 32 channels to eliminate 1x1
    y = gen_conv_block( #Sconv0
        conv=layers.SeparableConv2D(
            filters=32,
            kernel_size=5,
            #strides=(2,2),
            padding='same',
            kernel_regularizer=regularizers.l2(L2),
            name = "SepConv0"
        ),
        #pool=layers.MaxPooling2D((2, 2)),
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
            name = "GroupConv0"
        ),
        #pool=layers.MaxPooling2D((2, 2)),
        p_drop=P_DROP,
    )(y)
    
    # Base conv to collect information
    y = gen_conv_block(
        conv=layers.Conv2D(
            filters=32,
            kernel_size=5,
            #strides=(2,2),
            padding='same',
            kernel_regularizer=regularizers.l2(L2), # Add L2 regularization
            name = "Conv1"
        ),
        p_drop=P_DROP,
        #pool=layers.MaxPooling2D((2, 2)),
    )(y)
    
    y = gen_conv_block(
        conv=layers.SeparableConv2D(
            filters=64,
            kernel_size=5,
            padding='same',
            kernel_regularizer=regularizers.l2(L2),
            name = "SepConv1"   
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
            name = "GroupConv1"
        ),
        #pool=layers.MaxPooling2D((2, 2)),
        p_drop=P_DROP,
    )(y)

    # Base conv to collect information
    y = gen_conv_block(
        conv=layers.Conv2D(
            filters=32,
            kernel_size=5,
            #strides=(2,2),
            padding='same',
            kernel_regularizer=regularizers.l2(L2), # Add L2 regularization
            name = "Conv2"
        ),
        p_drop=P_DROP,
        #pool=layers.MaxPooling2D((2, 2)),
    )(y)
    y = gen_conv_block(
        conv=layers.SeparableConv2D(
            filters=64,
            kernel_size=5,
            padding='same',
            kernel_regularizer=regularizers.l2(L2),
            name = "SepConv2"   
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
            name = "GroupConv2"
        ),
        #pool=layers.MaxPooling2D((2, 2)),
        p_drop=P_DROP,
    )(y)

    # Base conv to collect information
    y = gen_conv_block(
        conv=layers.Conv2D(
            filters=32,
            kernel_size=5,
            #strides=(2,2),
            padding='same',
            kernel_regularizer=regularizers.l2(L2), # Add L2 regularization
            name = "Conv3"
        ),
        p_drop=P_DROP,
        #pool=layers.MaxPooling2D((2, 2)),
    )(y)
    
    
    return models.Model(inputs=x, outputs=y, name='Backbone')

def gen_head(in_shape, num_classes=12):
    x = layers.Input(in_shape)
    y = x
    y = layers.Conv2D( # Global Weighted Average Pooling
            # width, height, channels
            filters=in_shape[2],
            kernel_size=in_shape[0:2],
            padding='valid',
            groups=in_shape[2],
            use_bias=False,
            kernel_regularizer=regularizers.l2(L2), # Add L2 regularization
            kernel_constraint=softmax_constraint(), # Apply softmax constraint
            name = "GWAP"
    )(y)
    y = layers.Flatten()(y)
    #y = layers.GlobalAveragePooling2D()(y)
    y = gen_dense_block(
        dense=layers.Dense(
            units=64,
            kernel_regularizer=regularizers.l2(L2),
            name = "Dense0"
        ),
        p_drop=P_DROP,
    )(y)
    
    y = layers.Dense(
        units=num_classes,
        kernel_regularizer=regularizers.l2(L2),
        name = "Dense1"
    )(y)
    return models.Model(inputs=x, outputs=y, name='Head')

backbone = gen_backbone()
head = gen_head(backbone.output_shape[1:]) # Use the output shape of the backbone
model = TransferableModel(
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
printer.print(f"Training model '{MODEL_NAME}'...")
hist = model.fit(
    fit_kwargs={
        'x': train,
        'validation_data': val,
        'epochs': EPOCHS,
        'verbose': 2,
        'use_multiprocessing': True,
        'workers': 16,
        'max_queue_size': 64,
    },
    callback_kwargs={
        'save_dir': 'training/checkpoints',
        'reset_best_met': True, # Reset best metric for new training
    }
)

# Optional: Evaluate on test set after training
if test is not None:
    printer.print("\nEvaluating on test set...")
    # Prefetching for test set is still useful here if not done in load_datasets
    # If test_ds.cache().prefetch() was added in load_datasets, this can be removed too.
    # Assuming test_ds.prefetch() was added in load_datasets:
    del model
    model = TransferableModel.from_dir(
        checkpoint_dir='training/checkpoints',
        model_name=MODEL_NAME,
        optimizer=optimizers.AdamW(
            learning_rate=LEARNING_RATE,
            #weight_decay=L2,
        ),gwap-
        metrics=[metrics.SparseCategoricalAccuracy(name='accuracy')],
    )
    test = test.batch(VAL_BATCH_SIZE)
    
    hist = model.model.evaluate(
        x=test,
        verbose=2,
    )



