import tf_keras
import tensorflow as tf
from tf_keras import models, layers
from jutils import ColorPrinter, Colors, assert_dir, assert_file
import pathlib
import os
import time
import json # Import json
from savebestmetcallback import SaveBestMetCallback


printer = ColorPrinter(color=Colors.MAGENTA)



class Classifier:
    @classmethod
    def gen_conv_block(
        cls,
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

    @classmethod
    def gen_dense_block(
        cls,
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
    @classmethod
    def from_dir(
        cls,
        checkpoint_dir: str, # Base directory for checkpoints
        model_name: str,
        optimizer: tf_keras.optimizers.Optimizer,
        loss: tf_keras.losses.Loss,
        metrics = None,
    ):
        """
        Load a model from a directory. Assumes model files are in model_dir/model_name/
        """
        # Define the specific directory where this model's artifacts are stored
        model_subdir = os.path.join(checkpoint_dir, model_name)
        assert_dir(model_subdir)
        
        model_path = os.path.join(model_subdir, f'{model_name}.keras')
        assert_file(model_path)
        
        loaded_model = tf_keras.models.load_model(model_path)
        backbone, head = loaded_model.layers[0], loaded_model.layers[1]
        del loaded_model

        # Update paths to look inside the model-specific directory with new filenames
        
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
        printer_color = Colors.MAGENTA,
    ):
        self.printer = ColorPrinter(color=printer_color)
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