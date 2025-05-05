import numpy as np
import os
import tensorflow as tf
import tensorflow_model_optimization as tfmot
import tf_keras
from jlib.quantized_classifier import QauntizedClassifier
from jlib.get_common_voice import get_common_voice_dataset
from jlib.jutils import ColorPrinter, Colors
from jlib.tprfpr import TPRFPR
from jlib.trainingconfig import TrainingConfig
from pprint import pprint

tf_keras.backend.clear_session()
# Configure GPU Memory Growth
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
  try:
    # Currently, memory growth needs to be the same across GPUs
    for gpu in gpus:
      tf.config.experimental.set_memory_growth(gpu, True)
    logical_gpus = tf.config.experimental.list_logical_devices('GPU')
    print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
  except RuntimeError as e:
    # Memory growth must be set before GPUs have been initialized
    print(e)

printer = ColorPrinter(color=Colors.MAGENTA)

requantize = True

load_model = QauntizedClassifier.from_dir if requantize else QauntizedClassifier.from_quantized_dir

cfg = TrainingConfig(
    load_from_disk=False,
    model_name='gwep-cv-quant',
    p_drop=0.3,
    learning_rate=1e-5,
    l2=3e-5,
    train_batch_size=128,
    val_batch_size=2048,
    checkpoint_dir='checkpoints',
    epochs=50,
)

MODEL_NAME = 'gwep-cv' if requantize else cfg.model_name

printer.print(f"Loading model: {MODEL_NAME}")
model = load_model(
    checkpoint_dir=cfg.checkpoint_dir,
    model_name=MODEL_NAME,
    optimizer=tf_keras.optimizers.AdamW(learning_rate=cfg.learning_rate),
    loss=tf_keras.losses.SparseCategoricalCrossentropy(from_logits=True, name='loss'),
    metrics=[
        tf_keras.metrics.SparseCategoricalAccuracy(name='accuracy'),
        TPRFPR(name='ff-tpr', metric=TPRFPR.TPR, label=0),
        TPRFPR(name='ff-fpr', metric=TPRFPR.FPR, label=0),
        TPRFPR(name='compr', metric=TPRFPR.COMBINED, label=0),
        TPRFPR(name='0-tpr', metric=TPRFPR.TPR, label=1),
        TPRFPR(name='0-fpr', metric=TPRFPR.FPR, label=1),
    ],
    p_drop = cfg.p_drop,
    l2 = cfg.l2,
)


printer.print(f"Model loaded: {model.model_name}")
model.model.summary(expand_nested=True)

train, val, _, _, _ = get_common_voice_dataset(recompute=False, save=True, count=True)

train_squeezed = train.map(lambda x, y: (tf.squeeze(x, axis=-1), y))
val_squeezed = val.map(lambda x, y: (tf.squeeze(x, axis=-1), y))
del train,val

train: tf.data.Dataset = train_squeezed.batch(cfg.train_batch_size, num_parallel_calls=tf.data.AUTOTUNE)#.prefetch(buffer_size=tf.data.AUTOTUNE)
val: tf.data.Dataset = val_squeezed.batch(cfg.val_batch_size, num_parallel_calls=tf.data.AUTOTUNE)#.prefetch(buffer_size=tf.data.AUTOTUNE)


# Fine Tune
printer.print(f"Fine tuning model: {MODEL_NAME}")
hist = model.fit(
    fit_kwargs={
        'x': train,
        'validation_data': val,
        'initial_epoch': 0, # Use determined initial epoch
        'epochs': cfg.epochs,
        'use_multiprocessing': True,
        'workers': 16,
        'verbose': 2,
        'max_queue_size': 64,
    },
    callback_kwargs={
        'save_dir': cfg.checkpoint_dir, # Pass the base directory
        'reset_best_met': True, # Keep the best metric from previous training
        'monitor' : 'val_compr',
        'use_quantize_scope' : True,
        'model_suffix' : 'tf'
    }
)

eval_hist = model.model.evaluate(val, return_dict=True)
printer.print(f"QAT Evaluation results:")
pprint(eval_hist)
