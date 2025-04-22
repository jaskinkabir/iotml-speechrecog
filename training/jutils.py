from enum import Enum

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

class ColorPrinter:
    """
    A class to handle colored printing in the terminal.
    """
    def __init__(self, color: Colors = Colors.BLUE):
        self.color = color

    def print(self, text: str) -> None:
        """
        Print text in the specified color.
        
        Args:
            text (str): The text to print.
        """
        print(f"{self.color.value}{text}{Colors.RESET.value}")

def print_colored(text: str, color: Colors = Colors.BLUE) -> None:
    """
    Print text in a specified color.
    
    Args:
        text (str): The text to print.
        color (Colors): The color to use for printing.
    """
    print(f"{color.value}{text}{Colors.RESET.value}")