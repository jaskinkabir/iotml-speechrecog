import tf_keras
import tensorflow as tf
from tf_keras import models, layers
from .jutils import ColorPrinter, Colors, assert_dir, assert_file
import os
from .savebestmetcallback import SaveBestMetCallback
import tensorflow_model_optimization as tfmot
from .tprfpr import TPRFPR # Import TPRFPR
import numpy as np

printer = ColorPrinter(color=Colors.MAGENTA)


class QauntizedClassifier:
    @classmethod
    def from_quantized_dir(
        cls,
        checkpoint_dir: str, # Base directory for checkpoints
        model_name: str,
        optimizer: tf_keras.optimizers.Optimizer,
        loss: tf_keras.losses.Loss,
        metrics = None,
        p_drop = 0.0,
        l2 = 1e-6
    ):
        """
        Load a model from a directory. Assumes model files are in model_dir/model_name/
        """
        # Define the specific directory where this model's artifacts are stored
        model_subdir = os.path.join(checkpoint_dir, model_name)
        assert_dir(model_subdir)
        
        model_path = os.path.join(model_subdir, f'{model_name}.h5')
        assert_file(model_path)
        printer.print(f"Loading model file: {model_path}")
        # Pass TPRFPR to custom_objects
        # Wrap model loading in quantize_scope
        with tfmot.quantization.keras.quantize_scope():
            # Load model without compiling (optimizer state will not be loaded)
            loaded_model = tf_keras.models.load_model(model_path, custom_objects={'TPRFPR': TPRFPR}, compile=False)
        printer.print(f"Loaded model: {model_path}")    
        return cls(
            model=loaded_model,
            optimizer=optimizer, # Pass optimizer
            loss=loss,           # Pass loss
            metrics=metrics,     # Pass metrics
            model_name = model_name, # Pass model_name to the constructor
            p_drop = p_drop, # Pass dropout rate,
            l2 = l2
        )
    @classmethod
    def from_dir(
        cls,
        checkpoint_dir: str, # Base directory for checkpoints
        model_name: str,
        optimizer: tf_keras.optimizers.Optimizer,
        loss: tf_keras.losses.Loss,
        metrics = None,
        p_drop = 0.0,
        l2 = 1e-6
    ):
        """
        Load a model from a directory. Assumes model files are in model_dir/model_name/
        """
        # Define the specific directory where this model's artifacts are stored
        model_subdir = os.path.join(checkpoint_dir, model_name)
        assert_dir(model_subdir)
        
        model_path = os.path.join(model_subdir, f'{model_name}.keras')
        assert_file(model_path)
        
        printer.print(f"Loading model file: {model_path}")
        
        with tfmot.quantization.keras.quantize_scope():
            loaded_model = tf_keras.models.load_model(model_path)
        printer.print(f"Loaded model: {model_path}")
        
        backbone, head = loaded_model.layers[0], loaded_model.layers[1]
        
        printer.print("Quantizing backbone...")
        backbone = tfmot.quantization.keras.quantize_model(backbone)
        printer.print("Quantizing head...")
        head = tfmot.quantization.keras.quantize_model(head)
        model = tf_keras.models.Sequential([backbone, head], name=f"{model_name}-quant")
        printer.print(f"Quantized model: {model_name}")
        model_name = f"{model_name}-quant"
        
        del loaded_model, backbone, head
        
            
        
        return cls(
            model=model,
            optimizer=optimizer, 
            loss=loss, 
            metrics=metrics, 
            model_name = model_name,
            p_drop = p_drop, # Pass dropout rate
            l2 = l2,         # Pass L2 regularization
        )

    def __init__(self, model, optimizer, loss, metrics, model_name, p_drop, l2):
        self.model: tf_keras.Model = model
        self.optimizer = optimizer
        self.loss = loss
        self.metrics = metrics
        self.model_name = model_name

        for layer in model.layers:
            for layer in layer.layers:
                if hasattr(layer, 'submodules'):
                    for sublayer in layer.submodules:
                        if hasattr(sublayer, 'rate'):
                            sublayer.rate = p_drop
                            printer.print(f"Set dropout rate to {p_drop} for layer {sublayer.name}")
                        if hasattr(sublayer, 'kernel_regularizer') and hasattr(sublayer.kernel_regularizer, 'l2'):
                            sublayer.kernel_regularizer.l2 = l2#np.array(l2, dtype=np.float32)
                            printer.print(f"Set L2 regularization to {l2} for layer {sublayer.name}")

        arduino_input_shape = (20,32)
        model_input_shape = (None, 20, 32, 1)

        input_arduino = tf_keras.layers.Input(shape=arduino_input_shape, name='input_arduino')
        reshape = tf_keras.layers.Reshape(target_shape=model_input_shape[1:], name='arduin_reshape')(input_arduino)
        self.model = tf_keras.models.Model(inputs=input_arduino, outputs=self.model(reshape), name=model_name)
        
        
        
        self.model.compile(
            optimizer=self.optimizer,
            loss=self.loss,
            metrics=self.metrics,
            jit_compile=True,
        )

    def fit(self, callback_kwargs: dict, fit_kwargs: dict):
        """
        Fit the model.
        """
        
        
        
        # early_stop = tf_keras.callbacks.EarlyStopping(
        #     monitor=callback_kwargs['monitor'],
        #     patience=5,
        #     verbose=2,
        #     mode='max',
        #     restore_best_weights=True
        # )
        
        # Create the callback
        save_callback = SaveBestMetCallback(
            model_name=self.model_name, # Already handled above
            #model_suffix='h5',
            **callback_kwargs
        )

        # Fit the model
        # The history object returned here is independent of the one managed by the callback
        hist_obj = self.model.fit(callbacks=[save_callback], **fit_kwargs)

        # Return the history object from model.fit for potential immediate use,
        # although the callback handles persistent saving.
        return hist_obj