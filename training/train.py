from classifier import Classifier, gen_conv_block, gen_dense_block, SaveBestMetCallback
# Use the TFRecord version from gen_full_dataset
from gen_full_dataset import get_datasets
from tf_keras import layers, models, optimizers, losses, metrics
import tensorflow as tf
import time
from jutils import ColorPrinter, Colors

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

printer.print(f"Input shape for model: {input_shape}")
printer.print(f"Train element spec: {train.element_spec}")
printer.print(f"Validation element spec: {val.element_spec}")

p_drop = 0.0 # Dropout probability, set to 0.0 for no dropout
l2 = 1e-4
def gen_backbone():
    x = layers.Input(shape=input_shape)
    #x = layers.Rescaling(1./float(i16max))(x) # Example if using uint16
    y = gen_conv_block(
        conv=layers.SeparableConv2D(
            filters=32,
            kernel_size=5,
            strides=(2,2),
            padding='same',
            kernel_regularizer=tf.keras.regularizers.l2(l2), # Add L2 regularization
        ),
        pool=layers.MaxPooling2D((2, 2)),
    )(x)

    y = gen_conv_block(
        conv=layers.Conv2D(
            filters=64,
            kernel_size=5,
            strides=(2,2),
            groups=4,
            padding='same',
            kernel_regularizer=tf.keras.regularizers.l2(l2), # Add L2 regularization
        ),
        pool=layers.MaxPooling2D((2, 2)),
    )(y)
    
    y = gen_conv_block(
        conv=layers.Conv2D(
            filters=32,
            kernel_size=5,
            strides=(2,2),
            padding='same',
            kernel_regularizer=tf.keras.regularizers.l2(l2), # Add L2 regularization
        ),
        #pool=layers.MaxPooling2D((2, 2)),
    )(y)

    # y = gen_conv_block(
    #     conv=layers.Conv2D(
    #         filters=32,
    #         kernel_size=5,
    #         strides=(2,2)
    #     ),
    #     pool=layers.MaxPooling2D((2, 2)),
    # )(x)

    y = layers.GlobalAveragePooling2D()(y)
    return models.Model(inputs=x, outputs=y, name='Backbone')

def gen_head(in_shape):
    x = layers.Input(in_shape)
    y = gen_dense_block(
        units=32,
        activation=layers.ReLU(),
        batch_norm=layers.BatchNormalization(),
        p_drop=p_drop,
    )(x)
    y = layers.Dense(12)(y) # Assuming 12 output classes based on info or label_list
    return models.Model(inputs=x, outputs=y, name='Head')
backbone = gen_backbone()
head = gen_head(backbone.output_shape[1:]) # Use the output shape of the backbone
model = Classifier(
    backbone=backbone,
    head=head,
    # Use SparseCategoricalCrossentropy instance
    loss=losses.SparseCategoricalCrossentropy(from_logits=True),
    # Use Accuracy instance or string 'accuracy'
    metrics=[metrics.SparseCategoricalAccuracy(name='accuracy')],
    optimizer = optimizers.Adam(learning_rate=0.001),
)

# Batch and prefetch the datasets, assigning the result back
BATCH_SIZE = 64
VAL_BATCH_SIZE = 512 # Can be different from training batch size
train = train.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val = val.batch(VAL_BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

save_callback = SaveBestMetCallback(
    save_dir = 'training/checkpoints',
    best_met_file='best_met_initial.txt',
    model_file='best_model_initial.h5',
)


end_setup = time.perf_counter()
printer.print(f"Model setup time: {end_setup - end_dataloading:.2f} seconds")
printer.print(f"Total Setup time: {end_setup - start:.2f} seconds")
model.model.summary(expand_nested=True)
model.model.fit(
    train,
    validation_data=val,
    epochs=50,
    callbacks=[save_callback],
)

# Optional: Evaluate on test set after training
if test is not None:
    printer.print("\nEvaluating on test set...")
    test = test.batch(VAL_BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_loss, test_acc = model.evaluate(test)
    printer.print(f"Test Loss: {test_loss}, Test Accuracy: {test_acc}")




