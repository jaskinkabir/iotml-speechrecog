from jlib.jutils import ColorPrinter, Colors
from jlib.classifier import gen_conv_block
import tf_keras
from tf_keras import layers
import tensorflow as tf

def gen_gwap(in_channel_shape, num_classes, **gwap_kwargs):
    """
    Global Weighted Average Pooling (GWAP) layer.
    Kernel size should be equal to the shape of the input channels
    """
    def gwap(x):

        x = layers.Conv2D( # Global Weighted Average Pooling
                filters=num_classes,
                kernel_size=in_channel_shape,
                padding='valid',
                groups=num_classes,
                use_bias=False,
                kernel_constraint=softmax_constraint(), # Apply softmax constraint
                **gwap_kwargs,
        )(x)
    return gwap


class softmax_constraint(tf_keras.constraints.Constraint):
  """Applies softmax to the flattened kernel weights."""
  
  def __init__(self):
    super().__init__()
  def __call__(self, kernel):
    return tf.reshape(tf.nn.softmax(tf.reshape(kernel, [-1])), tf.shape(kernel))
    # Flatten the kernel, apply softmax, then reshape back
    # original_shape = tf.shape(kernel)
    # flat_kernel = tf.reshape(kernel, [-1])
    # softmax_kernel = tf.nn.softmax(flat_kernel) 
    # return tf.reshape(softmax_kernel, original_shape)