import tf_keras
import tensorflow as tf
from tf_keras import models, layers
from jutils import ColorPrinter, Colors
import pathlib
import os
import time
import json # Import json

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
        self.default_value = default_value # Store default_value

        # Define the specific directory for this model's artifacts
        self.model_save_dir = os.path.join(save_dir, self.model_name)

        # Update paths to point inside the model-specific directory with new filenames
        self.best_met_path = os.path.join(self.model_save_dir, 'best_met.txt')
        self.backbone_path = os.path.join(self.model_save_dir, 'backbone.keras')
        self.head_path = os.path.join(self.model_save_dir, 'head.keras')
        self.history_path = os.path.join(self.model_save_dir, 'history.json') # Path for history

        # Create the model-specific directory if it doesn't exist
        pathlib.Path(self.model_save_dir).mkdir(parents=True, exist_ok=True)

        self.history = {} # Initialize history dictionary

        if reset_best_met:
            self.best_met = self.default_value # Use stored default_value
            self.save_best_met()
            # Optionally clear existing history file if resetting
            if os.path.exists(self.history_path):
                 os.remove(self.history_path)
                 printer.print(f"Removed existing history file: {self.history_path}")
        else:
            self.read_best_met()
            self.read_history() # Load existing history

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
            # If the best_met file doesn't exist, initialize based on mode
            self.best_met = -float('inf') if self.mode == 'max' else float('inf')
            # Use initial_value_threshold if provided and better than default infinite
            if self.mode == 'max' and self.initial_value_threshold > self.best_met:
                 self.best_met = self.initial_value_threshold
            elif self.mode == 'min' and self.initial_value_threshold < self.best_met:
                 self.best_met = self.initial_value_threshold
            # Save the initialized value
            self.save_best_met()
        printer.print(f"Best metric read/initialized: {self.best_met}")

    def save_history(self):
        """Saves the accumulated history dictionary to a JSON file."""
        try:
            with open(self.history_path, 'w') as f:
                json.dump(self.history, f, indent=4)
        except Exception as e:
            printer.print(f"Error saving history to {self.history_path}: {e}")

    def read_history(self):
        """Loads history from the JSON file if it exists."""
        try:
            if os.path.exists(self.history_path):
                with open(self.history_path, 'r') as f:
                    self.history = json.load(f)
                    # Ensure loaded history values are lists
                    for key in self.history:
                        if not isinstance(self.history[key], list):
                            printer.print(f"Warning: History key '{key}' is not a list. Resetting history.")
                            self.history = {}
                            break
                    printer.print(f"Loaded existing history from {self.history_path}")
            else:
                self.history = {} # Start fresh if no file
        except json.JSONDecodeError:
            printer.print(f"Warning: Could not decode history file {self.history_path}. Starting fresh history.")
            self.history = {}
        except Exception as e:
            printer.print(f"Error reading history file {self.history_path}: {e}. Starting fresh history.")
            self.history = {}


    def on_epoch_end(self, epoch, logs=None):
        start = time.perf_counter()
        logs = logs or {}
        # Append logs to history
        for k, v in logs.items():
            # Ensure keys exist and are lists before appending
            self.history.setdefault(k, []).append(v)

        current = logs.get(self.monitor)
        if current is None:
             printer.print(f"Warning: Monitor metric '{self.monitor}' not found in logs. Skipping model save check.")
             # Still save history if not save_best_only
             if not self.save_best_only:
                 self.save_model
                 self.save_history()
             return # Cannot compare if monitor metric is missing

        if self.mode == 'max':
            # Use >= to save even if equal to the threshold
            is_current_better = current >= self.initial_value_threshold and current > self.best_met
        elif self.mode == 'min':
            # Use <= to save even if equal to the threshold
            is_current_better = current <= self.initial_value_threshold and current < self.best_met
        else:
            raise ValueError("Mode must be either 'max' or 'min'")

        if is_current_better:
            self.best_met = current
            self.save_best_met()
            if self.save_best_only:
                self.save_model()
                self.save_history() # Save history along with the best model
                #printer.print(f" Model and history saved (best)")

        if not self.save_best_only:
            self.save_model()
            self.save_history() # Save history every epoch if not save_best_only
            #printer.print(f" Model and history saved (epoch end)")
        end = time.perf_counter()
        printer.print(f"Epoch {epoch} completed in {end - start:.2f} seconds. Best metric: {self.best_met}. Model saved to {self.model_save_dir}")
        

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
        # Add compile=False if optimizer/loss/metrics are re-applied later
        backbone = models.load_model(backbone_path, compile=False)
        printer.print(f"Loading head from: {head_path}")
        head = models.load_model(head_path, compile=False)
        return cls(
            backbone=backbone,
            head=head,
            optimizer=optimizer, # Pass optimizer
            loss=loss,           # Pass loss
            metrics=metrics,     # Pass metrics
            model_name = model_name, # Pass model_name to the constructor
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
            model_name=self.model_name, # Already handled above
            **callback_kwargs
        )

        # Fit the model
        # The history object returned here is independent of the one managed by the callback
        hist_obj = self.model.fit(callbacks=[save_callback], **fit_kwargs)

        # Return the history object from model.fit for potential immediate use,
        # although the callback handles persistent saving.
        return hist_obj
        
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