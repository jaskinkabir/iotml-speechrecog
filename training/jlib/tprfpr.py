from tf_keras import metrics
import tensorflow as tf
class TPRFPR(metrics.Metric):
    TPR = 0
    FPR = 1
    COMBINED = 2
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
        elif self.metric_type == self.COMBINED:
            # Combined metric: TPR - FPR
            tpr = tf.math.divide_no_nan(self.tp, self.tp + self.fn)
            fpr = tf.math.divide_no_nan(self.fp, self.fp + self.tn)
            return tpr - fpr
    def reset_state(self): # Keras standard method name
        self.tp.assign(0.0)
        self.fp.assign(0.0)
        self.tn.assign(0.0)
        self.fn.assign(0.0)