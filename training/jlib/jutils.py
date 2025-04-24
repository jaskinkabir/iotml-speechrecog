from enum import Enum
import os
class Colors(Enum):
    """
    ANSI escape sequences for colored text in the terminal.
    """
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    RESET = "\033[0m"
    
def print_color(text: str, color: Colors) -> None:
    """
    Print text in the specified color.
    
    Args:
        text (str): The text to print.
        color (Colors): The color to print the text in.
    """
    print(f"{color.value}{text}{Colors.RESET.value}")

class ColorPrinter:
    """
    A class to handle colored printing in the terminal.
    """
    def __init__(self, color: Colors = Colors.BLUE):
        self.color = color

    def print(self, text: str, color=None) -> None:
        """
        Print text in the specified color.
        
        Args:
            text (str): The text to print.
            color (Colors, optional): The color to print the text in. If None, uses the instance's color.
        """
        if color is None:
            color = self.color.value
        else:
            color = color.value
        print(f"{color}{text}{Colors.RESET.value}")

def assert_file(path):
    assert os.path.exists(path), f"Path {path} does not exist"
    assert os.path.isfile(path), f"Path {path} is not a file"

def assert_dir(path):
    assert os.path.exists(path), f"Path {path} does not exist"
    assert os.path.isdir(path), f"Path {path} is not a directory"    
    
def get_use_legacy_keras(default=True):
    """
    Returns True if the environment variable 'USE_LEGACY_KERAS' is set to 'true' (case insensitive).
    If the environment variable is not set, returns the default value.
    """
    use_legacy_keras = os.getenv('USE_LEGACY_KERAS', str(default)).lower() == 'true'
    print_color("USING LEGACY KERAS" if use_legacy_keras else "USING KERAS 3", Colors.YELLOW)
    return use_legacy_keras
def set_use_legacy_keras():
    """
    Sets the environment variable 'USE_LEGACY_KERAS' 
    """
    os.environ['USE_LEGACY_KERAS'] = 'true'
    print_color("USE_LEGACY_KERAS set to true", Colors.YELLOW)