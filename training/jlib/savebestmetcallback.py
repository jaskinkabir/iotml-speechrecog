from jlib.jutils import ColorPrinter, Colors

from tf_keras import callbacks
import tf_keras

import json
import time
import pathlib
import os
import tensorflow_model_optimization as tfmot


class SaveBestMetCallback(callbacks.Callback):
    """
    Custom callback to save the best model based on a monitored metric.
    Also saves the training history to a JSON file.
    """
    
    def __init__(
        self,
        save_dir: str, # Base directory for checkpoints
        model_name: str,
        reset_best_met: bool = False,
        monitor: str = 'val_accuracy',
        mode: str = 'max',
        save_best_only: bool = True,
        initial_value_threshold: float = 0.0,
        default_value: float = 0.0, # Default value if resetting or no history
        printer_color = Colors.MAGENTA,
        model_suffix = 'keras', # Suffix for model file
        use_quantize_scope = False, # Flag for quantization scope
    ):
        super().__init__()
        self.model: tf_keras.Model = self.model
        self.printer = ColorPrinter(color=printer_color)
        
        self.use_quantize_scope = use_quantize_scope
        self.model_suffix = model_suffix
        
        
        
        self.model_name = model_name
        # self.reset_best_met = reset_best_met # No longer needed directly here, handled by logic below
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.initial_value_threshold = initial_value_threshold

        # Define the specific directory for this model's artifacts
        self.model_save_dir = os.path.join(save_dir, self.model_name)

        # Remove best_met_path
        # self.best_met_path = os.path.join(self.model_save_dir, 'best_met.txt')
        self.model_path = os.path.join(self.model_save_dir, f'{model_name}.{model_suffix}') 
        self.history_path = os.path.join(self.model_save_dir, 'history.json') 

        # Create the model-specific directory if it doesn't exist
        pathlib.Path(self.model_save_dir).mkdir(parents=True, exist_ok=True)

        self.history = {} 
        self.best_met = None # Initialize best_met attribute

        if reset_best_met:
            self.best_met = default_value
            self.history = {'best_met': self.best_met} # Start fresh history with best_met
            # Optionally clear existing history file if resetting
            if os.path.exists(self.history_path):
                 os.remove(self.history_path)
                 self.printer.print(f"Removed existing history file: {self.history_path}")
            self.printer.print(f"History reset. Initial best metric set to: {self.best_met}")
            self.save_history() # Save the initial state
        else:
            self.read_history() # Load existing history, which includes best_met
            # If best_met wasn't loaded (e.g., new file, old format), initialize it
            if self.best_met is None:
                self.printer.print(f"best_met not found in history, initializing.")
                # Initialize based on mode
                self.best_met = -float('inf') if self.mode == 'max' else float('inf')
                # Use initial_value_threshold if provided and better than default infinite
                if self.mode == 'max' and self.initial_value_threshold > self.best_met:
                     self.best_met = self.initial_value_threshold
                elif self.mode == 'min' and self.initial_value_threshold < self.best_met:
                     self.best_met = self.initial_value_threshold
                self.history['best_met'] = self.best_met # Store initial value in history dict
                self.save_history() # Save history with the newly initialized best_met
            self.printer.print(f"Best metric read/initialized from history: {self.best_met}")


    def save_model(self):
        """Saves the model to the specified path."""
        # Ensure the directory exists
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)

        # --- Add this block to delete existing file ---
        try:
            if os.path.exists(self.model_path):
                os.remove(self.model_path)
                self.printer.print(f"Removed existing model file: {self.model_path}", color=Colors.YELLOW)
        except OSError as e:
            self.printer.print(f"Error removing existing model file {self.model_path}: {e}", color=Colors.RED)
            # Decide if you want to proceed or stop if removal fails
            # For now, we'll let it try saving anyway
        # ---------------------------------------------
        self.inclue_optimizer = False if self.model_suffix == 'h5' else None
        if self.use_quantize_scope:
            with tfmot.quantization.keras.quantize_scope():
                self.model.save(self.model_path)
        else:
            self.model.save(self.model_path)

        self.printer.print(f"Saved model with {self.monitor}: {self.best_met:.4f} to {self.model_path}")

    def save_history(self):
        """Saves the accumulated history dictionary, including best_met, to a JSON file."""
        try:
            # Ensure the current best_met is in the history dict before saving
            self.history['best_met'] = self.best_met
            with open(self.history_path, 'w') as f:
                # Convert numpy types to native Python types for JSON serialization
                history_serializable = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in self.history.items()}
                # Ensure metric values within lists are also serializable
                for key, values in history_serializable.items():
                    if isinstance(values, list):
                         history_serializable[key] = [(float(val) if hasattr(val, 'item') else val) for val in values] # Convert numpy floats etc.
                    elif hasattr(values, 'item'): # Handle single scalar values like best_met
                         history_serializable[key] = float(values)


                json.dump(history_serializable, f, indent=4)
        except Exception as e:
            self.printer.print(f"Error saving history to {self.history_path}: {e}")

    def read_history(self):
        """Loads history from the JSON file if it exists and extracts best_met."""
        try:
            if os.path.exists(self.history_path):
                with open(self.history_path, 'r') as f:
                    self.history = json.load(f)
                    # Extract best_met if it exists
                    loaded_best_met = self.history.get('best_met')
                    if loaded_best_met is not None:
                        self.best_met = loaded_best_met
                        self.printer.print(f"Loaded best_met from history: {self.best_met}")
                    else:
                        self.printer.print("Warning: 'best_met' key not found in loaded history.")
                        self.best_met = None # Indicate it needs initialization

                    # Ensure other loaded history values are lists
                    for key in self.history:
                        if key != 'best_met' and not isinstance(self.history[key], list):
                            self.printer.print(f"Warning: History key '{key}' is not a list. Resetting non-best_met history.")
                            # Keep best_met, reset others
                            current_best = self.history.get('best_met')
                            self.history = {'best_met': current_best} if current_best is not None else {}
                            break
                    self.printer.print(f"Loaded existing history from {self.history_path}")
            else:
                self.history = {} # Start fresh if no file
                self.best_met = None # Indicate it needs initialization
        except json.JSONDecodeError:
            self.printer.print(f"Warning: Could not decode history file {self.history_path}. Starting fresh history.")
            self.history = {}
            self.best_met = None # Indicate it needs initialization
        except Exception as e:
            self.printer.print(f"Error reading history file {self.history_path}: {e}. Starting fresh history.")
            self.history = {}
            self.best_met = None # Indicate it needs initialization


    def on_epoch_end(self, epoch, logs=None):
        start = time.perf_counter_ns()
        logs = logs or {}
        # Append logs to history, ensuring keys exist and are lists
        for k, v in logs.items():
            # Convert potential tf/numpy floats to native Python floats
            log_value = float(v) if hasattr(v, 'item') else v
            self.history.setdefault(k, []).append(log_value)


        current = logs.get(self.monitor)
        if current is None:
             self.printer.print(f"Warning: Monitor metric '{self.monitor}' not found in logs. Skipping model save check.")
             # Still save history if not save_best_only
             if not self.save_best_only:
                 self.save_model() # Save model every epoch if configured
                 self.save_history() # Save history every epoch if configured
             return # Cannot compare if monitor metric is missing

        # Convert current metric to float for comparison
        current = float(current) if hasattr(current, 'item') else current


        # Ensure self.best_met is initialized for comparison
        if self.best_met is None:
             # This case should ideally be handled in __init__/read_history,
             # but as a fallback, initialize here if somehow missed.
             self.printer.print("Warning: self.best_met is None during epoch end comparison. Initializing.")
             self.best_met = -float('inf') if self.mode == 'max' else float('inf')
             # Use initial_value_threshold if provided and better than default infinite
             if self.mode == 'max' and self.initial_value_threshold > self.best_met:
                  self.best_met = self.initial_value_threshold
             elif self.mode == 'min' and self.initial_value_threshold < self.best_met:
                  self.best_met = self.initial_value_threshold
             self.history['best_met'] = self.best_met # Store initial value


        if self.mode == 'max':
            # Use >= for initial_value_threshold check, > for best_met comparison
            is_current_better = current >= self.initial_value_threshold and current > self.best_met
        elif self.mode == 'min':
            # Use <= for initial_value_threshold check, < for best_met comparison
            is_current_better = current <= self.initial_value_threshold and current < self.best_met
        else:
            # Should not happen if __init__ validates mode, but good practice
            self.printer.print(f"Error: Invalid mode '{self.mode}'. Cannot compare metrics.")
            return


        if is_current_better:
            old_best = self.best_met
            self.best_met = current
            self.printer.print(f"Metric {self.monitor} improved from {old_best:.4f} to {self.best_met:.4f}.")
            # Remove call to self.save_best_met()
            if self.save_best_only:
                self.save_model()
                self.save_history() # Save history along with the best model (history now includes updated best_met)
                #self.printer.print(f" Model and history saved (best)")

        # Save model and history every epoch if save_best_only is False
        if not self.save_best_only:
            self.save_model()
            self.save_history() # Save history every epoch (history includes potentially updated best_met)
            #self.printer.print(f" Model and history saved (epoch end)")

        # Save history only once per epoch if save_best_only is True and the metric didn't improve
        # This ensures the latest epoch's logs are always saved, even if it wasn't the best model epoch
        elif self.save_best_only and not is_current_better:
             self.save_history() # Save history to record the metrics for this epoch


        end = time.perf_counter_ns()
        duration_ms = (end - start) / 1_000_000
        self.printer.print(f"save func took {duration_ms:.4f} ms", color=Colors.YELLOW)
        
class SaveDistillerCallback(SaveBestMetCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.printer = ColorPrinter(color=Colors.CYAN)
        self.printer.print(f"SaveDistillerCallback initialized with model name: {self.model_name}")
    def save_model(self):
        self.model.student.save(self.model_path)