from jlib.jutils import ColorPrinter, Colors
import keras
from keras import ops



class softmax_constraint(keras.constraints.Constraint):
  """Applies softmax to the flattened kernel weights."""
  
  def __init__(self):
    super().__init__()
  def __call__(self, kernel):
    return ops.reshape(ops.nn.softmax(ops.reshape(kernel, [-1])), ops.shape(kernel))
    # Flatten the kernel, apply softmax, then reshape back
    # original_shape = ops.shape(kernel)
    # flat_kernel = ops.reshape(kernel, [-1])
    # softmax_kernel = ops.nn.softmax(flat_kernel) 
    # return ops.reshape(softmax_kernel, original_shape)