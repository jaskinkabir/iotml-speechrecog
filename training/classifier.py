import tf_keras
import tensorflow as tf
from tf_keras import models, layers

def gen_conv_block(
    conv: tf_keras.layers.Layer,
    batch_norm: tf_keras.layers.Layer = tf_keras.layers.BatchNormalization(),
    activation: tf_keras.layers.Layer = tf_keras.layers.ReLU(),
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
            x = batch_norm(x)
        if activation is not None:
            x = activation(x)
        if pool is not None:
            x = pool(x)
        if p_drop > 0.0:
            x = layers.Dropout(p_drop)(x)
        return x
    return block

def gen_dense_block(
    units: int,
    activation: tf_keras.layers.Layer = tf_keras.layers.ReLU(),
    batch_norm: tf_keras.layers.Layer = tf_keras.layers.BatchNormalization(),
    p_drop: float = 0.0,
):
    """
    Dense->
    Batchnorm->
    Activation (ReLU)->
    Dropout
    """
    def block(x):
        x = layers.Dense(units)(x)
        if batch_norm is not None:
            x = batch_norm(x)
        if activation is not None:
            x = activation(x)
        if p_drop > 0.0:
            x = layers.Dropout(p_drop)(x)
        return x
    return block
    

class Classifier:
    def __init__(
        self,
        backbone: tf_keras.Model,
        optimizer: tf_keras.optimizers.Optimizer,
        loss: tf_keras.losses.Loss,
        head: tf_keras.Model = layers.Identity(trainable=False),
        metrics = None
    ):
        self.backbone = backbone
        self.head = head
        self.optimizer = optimizer
        self.loss = loss
        self.metrics = metrics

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
    def fit(
        self,
        save_path = None,
        best_path = 'training/bestacc.txt',
        reset_best_acc = False,
        stop_patience = 10,
        fit_kwargs = {},
        ):
        checkpoint_callback = lambda: None
        if reset_best_acc:
            best_accuracy = 0
        else:
            with open(best_path, 'r+') as f:    
                best_accuracy = float(f.read())
        if save_path is not None:
            checkpoint_callback = tf_keras.callbacks.ModelCheckpoint(
                save_path,
                save_best_only=False,
                # monitor='val_accuracy',
                # mode='max',
                # initial_value_threshold=best_accuracy
            )
        early_stop = tf_keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=stop_patience,
            mode='max'
        )

        
        hist = self.model.fit(**fit_kwargs, callbacks=[])
        
        # best_accuracy_new = max(hist.history['val_accuracy'])
        # print(f"Best Validation Accuracy: {best_accuracy_new}")
        # if best_accuracy_new > best_accuracy:
        #     with open(best_path, 'w+') as f:
        #         f.write(str(best_accuracy_new))
        # return hist
        
    def evaluate(self, *args, **kwargs):
        return self.model.evaluate(*args, **kwargs)
    def save(self, path):
        self.model.save(path)
    def load(self, path):
        self.model = models.load_model(path)
        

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