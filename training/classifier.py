import tf_keras
import tensorflow as tf
from tf_keras import models, layers
from jutils import ColorPrinter, Colors
import pathlib
import os
import time

printer = ColorPrinter(color=Colors.MAGENTA)

def gen_conv_block(
    conv: tf_keras.layers.Layer,
    batch_norm: tf_keras.layers.Layer = tf_keras.layers.BatchNormalization,
    activation: tf_keras.layers.Layer = tf_keras.layers.ReLU,
    pool: tf_keras.layers.Layer = None,
    p_drop: float = 0.0,
):
    """
    Conv->
    Batchnorm->
    Activation (ReLU)->
    Pooling->
    Dropout
    """
    
    def block(x):
        x = conv(x)
        if batch_norm is not None:
            x = batch_norm()(x)
        if activation is not None:
            x = activation()(x)
        if pool is not None:
            x = pool(x)
        if p_drop > 0.0:
            x = layers.Dropout(p_drop)(x)
        return x
    return block

def gen_dense_block(
    dense: tf_keras.layers.Layer,
    activation: tf_keras.layers.Layer = tf_keras.layers.ReLU,
    batch_norm: tf_keras.layers.Layer = tf_keras.layers.BatchNormalization,
    p_drop: float = 0.0,
):
    """
    Dense->
    Batchnorm->
    Activation (ReLU)->
    Dropout
    """
    def block(x):
        x = dense(x)
        if batch_norm is not None:
            x = batch_norm()(x)
        if activation is not None:
            x = activation()(x)
        if p_drop > 0.0:
            x = layers.Dropout(p_drop)(x)
        return x
    return block


class SaveBestMetCallback(tf_keras.callbacks.Callback):
    def __init__(
        self,
        backbone: tf_keras.Model,
        head: tf_keras.Model,
        save_dir: str, # Base directory for checkpoints
        model_name: str,
        reset_best_met: bool = False,
        monitor: str = 'val_accuracy',
        mode: str = 'max',
        save_best_only: bool = True,
        initial_value_threshold: float = 0.0,
        default_value: float = 0.0,
    ):
        super().__init__()
        # self.save_dir = save_dir # Keep original base dir if needed elsewhere, otherwise remove
        self.model_name = model_name
        self.backbone = backbone
        self.head = head
        self.reset_best_met = reset_best_met
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.initial_value_threshold = initial_value_threshold

        # Define the specific directory for this model's artifacts
        self.model_save_dir = os.path.join(save_dir, self.model_name)

        # Update paths to point inside the model-specific directory with new filenames
        self.best_met_path = os.path.join(self.model_save_dir, 'best_met.txt')
        self.backbone_path = os.path.join(self.model_save_dir, 'backbone.keras')
        self.head_path = os.path.join(self.model_save_dir, 'head.keras')

        # Create the model-specific directory if it doesn't exist
        pathlib.Path(self.model_save_dir).mkdir(parents=True, exist_ok=True)

        if reset_best_met:
            self.best_met = default_value
            self.save_best_met()
        else:
            self.read_best_met()

    def save_model(self):
        self.backbone.save(self.backbone_path)
        self.head.save(self.head_path)

    def save_best_met(self):
        printer.print(f"Save bestmet: {self.best_met}")
        with open(self.best_met_path, 'w') as f:
            f.write(str(self.best_met))

    def read_best_met(self):
        try:
            with open(self.best_met_path, 'r') as f:
                self.best_met = float(f.read())
        except FileNotFoundError:
            # If the best_met file doesn't exist, initialize and save it
            self.best_met = self.initial_value_threshold # Or default_value depending on desired logic
            self.save_best_met() # This also creates the directory if needed
        printer.print(f"Best metric read: {self.best_met}")

    def on_epoch_end(self, epoch, logs=None):
        #start = time.perf_counter()
        current = logs.get(self.monitor)
        if self.mode == 'max':
            is_current_better = current > self.initial_value_threshold and current > self.best_met
        elif self.mode == 'min':
            is_current_better = current < self.initial_value_threshold and current < self.best_met
        else:
            raise ValueError("Mode must be either 'max' or 'min'")
        if is_current_better:
            self.best_met = current
            self.save_best_met()
            if self.save_best_only:
                self.save_model()
                #printer.print(f" Model saved")
                #printer.print(f" Save Time: {time.perf_counter() - start:.3f}s")
        if not self.save_best_only:
            self.save_model()
            #printer.print(f" Save Time: {time.perf_counter() - start:.3f}s")
        

class Classifier:
    
    @classmethod
    def from_dir(
        cls,
        model_dir: str, # Base directory for checkpoints
        model_name: str,
        optimizer: tf_keras.optimizers.Optimizer,
        loss: tf_keras.losses.Loss,
        metrics = None,
    ):
        """
        Load a model from a directory. Assumes model files are in model_dir/model_name/
        """
        # Define the specific directory where this model's artifacts are stored
        model_subdir = os.path.join(model_dir, model_name)

        # Update paths to look inside the model-specific directory with new filenames
        head_path = os.path.join(model_subdir, 'head.keras')
        if not os.path.exists(head_path):
            # Try .h5 for backward compatibility if needed, otherwise remove this block
            # head_path_h5 = os.path.join(model_subdir, 'head.h5')
            # if os.path.exists(head_path_h5):
            #     head_path = head_path_h5
            # else:
                raise FileNotFoundError(f"Head file not found at {head_path}")

        backbone_path = os.path.join(model_subdir, 'backbone.keras')
        if not os.path.exists(backbone_path):
            # Try .h5 for backward compatibility if needed, otherwise remove this block
            # backbone_path_h5 = os.path.join(model_subdir, 'backbone.h5')
            # if os.path.exists(backbone_path_h5):
            #     backbone_path = backbone_path_h5
            # else:
                raise FileNotFoundError(f"Backbone file not found at {backbone_path}")

        # Load the model
        printer.print(f"Loading backbone from: {backbone_path}")
        backbone = models.load_model(backbone_path)
        printer.print(f"Loading head from: {head_path}")
        head = models.load_model(head_path)
        return cls(
            backbone=backbone,
            head=head,
            optimizer=optimizer,
            loss=loss,
            metrics=metrics,
            model_name = model_name,
        )
    
    
    def __init__(
        self,
        backbone: tf_keras.Model,
        optimizer: tf_keras.optimizers.Optimizer,
        loss: tf_keras.losses.Loss,
        head: tf_keras.Model = layers.Identity(trainable=False),
        metrics = None,
        model_name: str = '',
    ):
        self.backbone = backbone
        self.head = head
        self.optimizer = optimizer
        self.loss = loss
        self.metrics = metrics
        self.model_name = model_name

        self.model = models.Sequential([
            backbone,
            head
        ])
        
        self.model.compile(
            optimizer=self.optimizer,
            loss=self.loss,
            metrics=self.metrics,
            jit_compile=True,
        )
    def replace_head(self, new_head: tf_keras.Model):
        """
        Replace the head of the model with a new head.
        """
        self.head = new_head
        self.model = models.Sequential([
            self.backbone,
            self.head
        ])
        
        self.model.compile(
            optimizer=self.optimizer,
            loss=self.loss,
            metrics=self.metrics,
            jit_compile=True,
        )
    def freeze_backbone(self):
        """
        Freeze the backbone of the model.
        """
        self.backbone.trainable = False
        self.model = models.Sequential([
            self.backbone,
            self.head
        ])
        self.model.compile(
            optimizer=self.optimizer,
            loss=self.loss,
            metrics=self.metrics,
            jit_compile=True,
        )
    def fit(self, callback_kwargs, fit_kwargs):
        """
        Fit the model.
        """
        # Create the callback
        save_callback = SaveBestMetCallback(
            backbone=self.backbone,
            head=self.head,
            model_name=self.model_name,
            **callback_kwargs
        )
        
        # Fit the model
        hist = self.model.fit(callbacks=[save_callback], **fit_kwargs)
        
        return hist
        
    def evaluate(self, *args, **kwargs):
        return self.model.evaluate(*args, **kwargs)
        

class TPRFPR(tf_keras.metrics.Metric):
    TPR = 0
    FPR = 1
    def __init__(self, name='tprfpr', metric=TPR, label=1, **kwargs):
        super().__init__(name=name, **kwargs)
        self.metric_type = metric # Renamed to avoid conflict with metrics list
        self.label = tf.constant(label, dtype=tf.int64) # Store label as a tensor

        # Use standard names for clarity, matching the result formulas
        self.tp = self.add_weight(name='tp', initializer='zeros', dtype=tf.float32) # True Positives
        self.fp = self.add_weight(name='fp', initializer='zeros', dtype=tf.float32) # False Positives
        self.tn = self.add_weight(name='tn', initializer='zeros', dtype=tf.float32) # True Negatives
        self.fn = self.add_weight(name='fn', initializer='zeros', dtype=tf.float32) # False Negatives

    def update_state(self, y_true, y_pred, sample_weight=None):
        # y_pred are logits (from model output with SparseCategoricalCrossentropy(from_logits=True))
        predicted_labels = tf.cast(tf.argmax(y_pred, axis=-1), dtype=tf.int64)
        # y_true are sparse integer labels
        true_labels = tf.cast(tf.squeeze(y_true), dtype=tf.int64) # Ensure correct shape and type

        # Create boolean masks for the target label
        is_true_positive_label = tf.equal(true_labels, self.label)
        is_pred_positive_label = tf.equal(predicted_labels, self.label)
        is_true_negative_label = tf.not_equal(true_labels, self.label)
        is_pred_negative_label = tf.not_equal(predicted_labels, self.label)

        # Calculate TP, FP, TN, FN using boolean logic
        tp_batch = tf.logical_and(is_true_positive_label, is_pred_positive_label)
        fp_batch = tf.logical_and(is_true_negative_label, is_pred_positive_label)
        tn_batch = tf.logical_and(is_true_negative_label, is_pred_negative_label)
        fn_batch = tf.logical_and(is_true_positive_label, is_pred_negative_label)

        # Cast boolean masks to float and sum
        tp = tf.reduce_sum(tf.cast(tp_batch, self.dtype))
        fp = tf.reduce_sum(tf.cast(fp_batch, self.dtype))
        tn = tf.reduce_sum(tf.cast(tn_batch, self.dtype))
        fn = tf.reduce_sum(tf.cast(fn_batch, self.dtype))

        # Apply sample weights if provided (optional, but good practice)
        if sample_weight is not None:
            sample_weight = tf.cast(sample_weight, self.dtype)
            # Adjust counts by sample weight - this requires careful thought if weights aren't binary
            # For simplicity, assuming binary weights or no weights for now.
            # If using sample weights, you might need to weight the boolean masks before summing.
            pass # Add weighted logic here if needed

        # Update the state variables
        self.tp.assign_add(tp)
        self.fp.assign_add(fp)
        self.tn.assign_add(tn)
        self.fn.assign_add(fn)

    def result(self):
        if self.metric_type == self.TPR:
            # TPR = TP / (TP + FN)
            denominator_tpr = self.tp + self.fn
            return tf.math.divide_no_nan(self.tp, denominator_tpr)
        elif self.metric_type == self.FPR:
            # FPR = FP / (FP + TN)
            denominator_fpr = self.fp + self.tn
            return tf.math.divide_no_nan(self.fp, denominator_fpr)
        else:
            # Should not happen, but return 0 as a fallback
            return tf.constant(0.0, dtype=self.dtype)

    def reset_state(self): # Keras standard method name
        self.tp.assign(0.0)
        self.fp.assign(0.0)
        self.tn.assign(0.0)
        self.fn.assign(0.0)