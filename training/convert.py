import numpy as np
import tensorflow as tf
import tf_keras
import tensorflow_model_optimization as tfmot
import tensorflow.lite as tflite
import os
from jlib.jutils import ColorPrinter, Colors, assert_dir, assert_file
from jlib.get_common_voice import get_common_voice_dataset

qat_path = 'checkpoints/gwep-cv-quant/gwep-cv-quant.tf'
base_path = 'checkpoints/gwep-cv/gwep-cv.keras'


printer = ColorPrinter(color=Colors.MAGENTA)

with tfmot.quantization.keras.quantize_scope():
  model: tf_keras.models.Model = tf_keras.models.load_model(qat_path, compile=False)
model.summary(expand_nested=True)

_, val, _, spec, _ = get_common_voice_dataset()

# squeeze inputs
val = val.map(lambda x, y: (tf.squeeze(x, axis=-1), y))

printer.print(spec)

def representative_data_gen():
  for input_value, _ in val.batch(1):
    yield [tf.cast(input_value, tf.float32)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8  
tflite_quant_model = converter.convert()
# Save the TFLite model
with open("model.tflite", "wb") as f:
    f.write(tflite_quant_model)
#Test in Python
os.system('xxd -c 60 -i model.tflite > ../embedded/Proj2/include/model.h')
os.system("sed -i 's/unsigned char/const unsigned char/g' ../embedded/Proj2/include/model.h")
os.system("sed -i 's/const/alignas(8) const/g' ../embedded/Proj2/include/model.h")

# Initialize the TFLite interpreter
interpreter = tf.lite.Interpreter(model_content=tflite_quant_model)

# Allocate the tensors
interpreter.allocate_tensors()

# Get input/output layer information
i_details = interpreter.get_input_details()[0]
o_details = interpreter.get_output_details()[0]

# Get input quantization parameters.
i_quant = i_details["quantization_parameters"]
i_scale      = i_quant['scales'][0]
i_zero_point = i_quant['zero_points'][0]

num_correct_samples = 0
num_total_samples   = len(list(val))





predictions = np.zeros(num_total_samples, dtype=np.int32)
ground_truth = np.zeros(num_total_samples, dtype=np.int32)

for i, (i_value, o_value) in enumerate(val.batch(1)):
  i_value = (i_value / i_scale) + i_zero_point
  i_value = tf.cast(i_value, dtype=tf.int8)
  interpreter.set_tensor(i_details["index"], i_value)
  interpreter.invoke()
  o_pred = interpreter.get_tensor(o_details["index"])

  
  o_pred_label = tf.argmax(o_pred, axis=1).numpy()[0] # Get the single predicted label
  o_value_label = o_value.numpy()[0] # Get the single true label
  
  predictions[i] = o_pred_label
  ground_truth[i] = o_value_label
  
# Metrics for label 0 (firefox)
tp_0 = np.sum((predictions == 0) & (ground_truth == 0))
tn_0 = np.sum((predictions != 0) & (ground_truth != 0))
fp_0 = np.sum((predictions == 0) & (ground_truth != 0))
fn_0 = np.sum((predictions != 0) & (ground_truth == 0))

# Metrics for label 1 (zero)
tp_1 = np.sum((predictions == 1) & (ground_truth == 1))
tn_1 = np.sum((predictions != 1) & (ground_truth != 1))
fp_1 = np.sum((predictions == 1) & (ground_truth != 1))
fn_1 = np.sum((predictions != 1) & (ground_truth == 1))

num_correct_samples = np.sum(predictions == ground_truth)


# Calculate metrics for label 0 (firefox)
tpr_0 = tp_0 / (tp_0 + fn_0) if (tp_0 + fn_0) > 0 else 0
fpr_0 = fp_0 / (fp_0 + tn_0) if (fp_0 + tn_0) > 0 else 0

printer.print(f"Firefox (0) - TPR: {tpr_0:.4f}, FPR: {fpr_0:.4f}")

# Calculate metrics for label 1 (zero)
tpr_1 = tp_1 / (tp_1 + fn_1) if (tp_1 + fn_1) > 0 else 0
fpr_1 = fp_1 / (fp_1 + tn_1) if (fp_1 + tn_1) > 0 else 0

printer.print(f"Zero (1)    - TPR: {tpr_1:.4f}, FPR: {fpr_1:.4f}")

accuracy = num_correct_samples / num_total_samples if num_total_samples > 0 else 0

printer.print(f"Overall Accuracy: {accuracy:.4f}")
