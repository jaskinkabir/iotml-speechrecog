import json
import os
import pathlib
from dataclasses import dataclass, field, asdict
from .jutils import assert_dir, assert_file, ColorPrinter, Colors

@dataclass
class TrainingConfig:
    """
    Configuration class for training hyperparameters.
    """
    
    load_from_disk: bool = False
    
    # Model parameters
    model_name: str = 'default_model'
    teacher_name: str = 'default_teacher'
    
    # Training parameters
    train_batch_size: int = 32
    val_batch_size: int = 32
    p_drop: float = 0.0
    l2: float = 0.01
    epochs: int = 10
    learning_rate: float = 0.001
    alpha: float = 0.5
    temperature: float = 1.0
    
    printer_color = Colors.MAGENTA

    
    # Checkpoint parameters
    checkpoint_dir: str = 'checkpoints/'
    
    def create_config(self):
        """
        Create a configuration file for the training parameters.
        """
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        os.makedirs(self.model_dir, exist_ok=True)
        
        
        
        
        # Save the configuration to a JSON file
        with open(self.config_path, 'w') as f:
            json.dump(asdict(self), f, indent=4)
        
        self.printer.print(f"Configuration saved to {self.config_path}")
    
    def load_config(self):
        """
        Load the configuration from a JSON file.
        """
        assert_dir(self.checkpoint_dir)
        assert_dir(self.model_dir)
        assert_file(self.config_path)
    
        
        with open(self.config_path, 'r') as f:
            config = json.load(f)
        
        #ensure that all keys are present in the config
        
        for key in asdict(self).keys():
            if key not in config:
                raise KeyError(f"Key '{key}' not found in the configuration file.")

        for key, value in config.items():
            setattr(self, key, value)
        
        self.printer.print(f"Loaded configuration from {self.config_path}")
    
    
    def __post_init__(self):
        self.printer = ColorPrinter(color=self.printer_color)
        self.model_dir = os.path.join(self.checkpoint_dir, self.model_name)
        self.teacher_dir = os.path.join(self.checkpoint_dir, self.teacher_name)
        
        self.config_path = os.path.join(self.checkpoint_dir, f'{self.model_name}_traincfg.json')
        if self.load_from_disk:
            self.load_config()
        else:
            self.create_config()
    
    def set_model_name(self, model_name):
        """
        Set the model name and update the model directory.
        """
        self.model_name = model_name
        self.model_dir = os.path.join(self.checkpoint_dir, self.model_name)
        self.config_path = os.path.join(self.checkpoint_dir, f'{self.model_name}_traincfg.json')
        self.create_config()
