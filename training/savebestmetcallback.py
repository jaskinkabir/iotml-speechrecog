import os
import json
import time
import pathlib
import tensorflow as tf
from tf_keras import layers, optimizers, losses, metrics
import tf_keras
from jutils import ColorPrinter, Colors


class SaveBestMetCallback(tf_keras.callbacks.Callback):
    def __init__(
        self,
        save_dir: str, # Base directory for checkpoints
        model_name: str,
        reset_best_met: bool = False,
        monitor: str = 'val_accuracy',
        mode: str = 'max',
        save_best_only: bool = True,
        initial_value_threshold: float = 0.0,
        default_value: float = 0.0,
        printer_color = Colors.MAGENTA,
    ):
        super().__init__()
        self.printer = ColorPrinter(color=Colors.MAGENTA)
        
        
        
        self.model_name = model_name
        self.reset_best_met = reset_best_met
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.initial_value_threshold = initial_value_threshold
        self.default_value = default_value # Store default_value

        # Define the specific directory for this model's artifacts
        self.model_save_dir = os.path.join(save_dir, self.model_name)

        self.best_met_path = os.path.join(self.model_save_dir, 'best_met.txt')
        self.model_path = os.path.join(self.model_save_dir, f'{model_name}.keras') 
        self.history_path = os.path.join(self.model_save_dir, 'history.json') 

        # Create the model-specific directory if it doesn't exist
        pathlib.Path(self.model_save_dir).mkdir(parents=True, exist_ok=True)

        self.history = {} 

        if reset_best_met:
            self.best_met = self.default_value 
            self.save_best_met()
            # Optionally clear existing history file if resetting
            if os.path.exists(self.history_path):
                 os.remove(self.history_path)
                 self.printer.print(f"Removed existing history file: {self.history_path}")
        else:
            self.read_best_met()
            self.read_history() # Load existing history

    def save_model(self):
        self.model.save(self.model_path, save_format='keras')

    def save_best_met(self):
        self.printer.print(f"Save bestmet: {self.best_met}")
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
        self.printer.print(f"Best metric read/initialized: {self.best_met}")

    def save_history(self):
        """Saves the accumulated history dictionary to a JSON file."""
        try:
            with open(self.history_path, 'w') as f:
                json.dump(self.history, f, indent=4)
        except Exception as e:
            self.printer.print(f"Error saving history to {self.history_path}: {e}")

    def read_history(self):
        """Loads history from the JSON file if it exists."""
        try:
            if os.path.exists(self.history_path):
                with open(self.history_path, 'r') as f:
                    self.history = json.load(f)
                    # Ensure loaded history values are lists
                    for key in self.history:
                        if not isinstance(self.history[key], list):
                            self.printer.print(f"Warning: History key '{key}' is not a list. Resetting history.")
                            self.history = {}
                            break
                    self.printer.print(f"Loaded existing history from {self.history_path}")
            else:
                self.history = {} # Start fresh if no file
        except json.JSONDecodeError:
            self.printer.print(f"Warning: Could not decode history file {self.history_path}. Starting fresh history.")
            self.history = {}
        except Exception as e:
            self.printer.print(f"Error reading history file {self.history_path}: {e}. Starting fresh history.")
            self.history = {}


    def on_epoch_end(self, epoch, logs=None):
        start = time.perf_counter_ns()
        logs = logs or {}
        # Append logs to history
        for k, v in logs.items():
            # Ensure keys exist and are lists before appending
            self.history.setdefault(k, []).append(v)

        current = logs.get(self.monitor)
        if current is None:
             self.printer.print(f"Warning: Monitor metric '{self.monitor}' not found in logs. Skipping model save check.")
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
                #self.printer.print(f" Model and history saved (best)")

        if not self.save_best_only:
            self.save_model()
            self.save_history() # Save history every epoch if not save_best_only
            #self.printer.print(f" Model and history saved (epoch end)")
        end = time.perf_counter_ns()
        duration_ms = (end - start) / 1_000_000
        self.printer.print(f"save func took {duration_ms:.4f} ms", color=Colors.YELLOW)