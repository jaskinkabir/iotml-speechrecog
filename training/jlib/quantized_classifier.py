import tf_keras
from tf_keras import models, layers
from .jutils import ColorPrinter, Colors, assert_dir, assert_file
import os
from .savebestmetcallback import SaveBestMetCallback
import tensorflow_model_optimization as tfmot
from .tprfpr import TPRFPR # Import TPRFPR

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
        )
    @classmethod
    def from_dir(
        cls,
        checkpoint_dir: str, # Base directory for checkpoints
        model_name: str,
        optimizer: tf_keras.optimizers.Optimizer,
        loss: tf_keras.losses.Loss,
        metrics = None,
        p_drop = 0.0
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
        )

    def __init__(self, model, optimizer, loss, metrics, model_name):
        self.model: tf_keras.Model = model
        self.optimizer = optimizer
        self.loss = loss
        self.metrics = metrics
        self.model_name = model_name

        for layer in model.layers:
            if isinstance(layer, tf_keras.layers.Dropout):
                layer.rate = p_drop
                printer.print(f'Setting layer {layer.name} rate to {p_drop}')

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
            model_name=self.model_name, # Already handled above
            model_suffix='h5',
            **callback_kwargs
        )

        # Fit the model
        # The history object returned here is independent of the one managed by the callback
        hist_obj = self.model.fit(callbacks=[save_callback], **fit_kwargs)

        # Return the history object from model.fit for potential immediate use,
        # although the callback handles persistent saving.
        return hist_obj