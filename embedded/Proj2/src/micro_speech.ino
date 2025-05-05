/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <TensorFlowLite.h>

#include "audio_provider.h"
#include "command_responder.h"
#include "feature_provider.h"
#include "main_functions.h"
#include "micro_features_micro_model_settings.h"
#include "micro_features_model.h"
#include "recognize_commands.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

// #undef PROFILE_MICRO_SPEECH

// Globals, used for compatibility with Arduino-style sketches.
namespace {
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* model_input = nullptr;
FeatureProvider* feature_provider = nullptr;
RecognizeCommands* recognizer = nullptr;
int32_t previous_time = 0;

// Create an area of memory to use for input, output, and intermediate arrays.
// The size of this will depend on the model you're using, and may need to be
// determined by experimentation.
constexpr int kTensorArenaSize = 128 * 1024;
// Keep aligned to 16 bytes for CMSIS
alignas(16) uint8_t tensor_arena[kTensorArenaSize];
int8_t feature_buffer[kFeatureElementCount];
int8_t* model_input_buffer = nullptr;
}  // namespace

int argmax(int8_t* scores, int size) {
  int max_index = 0;
  int8_t max_value = scores[0];
  for (int i = 1; i < size; ++i) {
    if (scores[i] > max_value) {
      max_value = scores[i];
      max_index = i;
    }
  }
  return max_index;
}

// The name of this function is important for Arduino compatibility.
void setup() {
  delay(1000);
  Serial.begin(115200);
  while (!Serial) {
    delay(10);  // Wait for serial port to connect. Needed for native USB port only
  }
  Serial.println("Starting up...");
  MicroPrintf("Initializing...");
  tflite::InitializeTarget();

  // Map the model into a usable data structure. This doesn't involve any
  // copying or parsing, it's a very lightweight operation.
  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    MicroPrintf(
        "Model provided is schema version %d not equal "
        "to supported version %d.",
        model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  // Pull in only the operation implementations we need.
  // This relies on a complete list of all the ops needed by this graph.
  // An easier approach is to just use the AllOpsResolver, but this will
  // incur some penalty in code space for op implementations that are not
  // needed by this graph.
  //
  // tflite::AllOpsResolver resolver;
  // NOLINTNEXTLINE(runtime-global-variables)
  static tflite::MicroMutableOpResolver<9> micro_op_resolver;
  if (micro_op_resolver.AddDepthwiseConv2D() != kTfLiteOk) {
    return;
  }
  if (micro_op_resolver.AddConv2D() != kTfLiteOk) {
    return;
  }
  if (micro_op_resolver.AddFullyConnected() != kTfLiteOk) {
    return;
  }
  if (micro_op_resolver.AddReshape() != kTfLiteOk) {
    return;
  }
  if (micro_op_resolver.AddMaxPool2D() != kTfLiteOk) {
    return;
  }
  if (micro_op_resolver.AddQuantize() != kTfLiteOk) {
    return;
  }
  if (micro_op_resolver.AddShape() != kTfLiteOk) {
    return;
  }
  if (micro_op_resolver.AddStridedSlice() != kTfLiteOk) {
    return;
  }
  if (micro_op_resolver.AddPack() != kTfLiteOk) {
    return;
  }
  // Build an interpreter to run the model with.
  static tflite::MicroInterpreter static_interpreter(
      model, micro_op_resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  // Allocate memory from the tensor_arena for the model's tensors.
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    MicroPrintf("AllocateTensors() failed");
    return;
  }

  // Get information about the memory area to use for the model's input.
  model_input = interpreter->input(0);
  if (model_input->dims->size != 4) {
    MicroPrintf("Bad input tensor: dims->size is not 3");
    MicroPrintf("model_input->dims->size: %d", model_input->dims->size);
    return;
  }
  if (model_input->dims->data[0] != 1) {
    MicroPrintf("Bad input tensor: dims->data[0] is not 1");
    MicroPrintf("model_input->dims->data[0]: %d", model_input->dims->data[0]);
    return;
  }
  if (model_input->dims->data[1] != kFeatureSliceCount) {
    MicroPrintf("Bad input tensor: dims->data[1] is not %d",
                kFeatureSliceCount);
    MicroPrintf("model_input->dims->data[1]: %d", model_input->dims->data[1]);
    return;
  }
  if (model_input->dims->data[2] != kFeatureSliceSize) {
    MicroPrintf("Bad input tensor: dims->data[2] is not %d",
                kFeatureSliceSize);
    MicroPrintf("model_input->dims->data[2]: %d", model_input->dims->data[2]);
    return;
  }
  if (model_input->dims->data[3] != 1) {
    MicroPrintf("Bad input tensor: dims->data[3] is not 1");
    MicroPrintf("model_input->dims->data[3]: %d", model_input->dims->data[3]);
    return;
  }
  if (model_input->type != kTfLiteInt8) {
    MicroPrintf("Bad input tensor: type is not kTfLiteInt8");
    MicroPrintf("model_input->type: %d", model_input->type);
    return;
  }
  model_input_buffer = model_input->data.int8;

  // Prepare to access the audio spectrograms from a microphone or other source
  // that will provide the inputs to the neural network.
  // NOLINTNEXTLINE(runtime-global-variables)
  static FeatureProvider static_feature_provider(kFeatureElementCount,
                                                 feature_buffer);
  feature_provider = &static_feature_provider;

  static RecognizeCommands static_recognizer;
  recognizer = &static_recognizer;

  previous_time = 0;

  // start the audio
  TfLiteStatus init_status = InitAudioRecording();
  if (init_status != kTfLiteOk) {
    MicroPrintf("Unable to initialize audio");
    return;
  }

  MicroPrintf("Initialization complete");
  Serial.println("Listening...");
}


// The name of this function is important for Arduino compatibility.
void loop() {
  const uint32_t prof_start = millis();
  static uint32_t prof_count = 0;
  static uint32_t prof_sum = 0;
  static uint32_t prof_min = std::numeric_limits<uint32_t>::max();
  static uint32_t prof_max = 0;

  // Fetch the spectrogram for the current time.
  const int32_t current_time = LatestAudioTimestamp();
  int how_many_new_slices = 0;
  TfLiteStatus feature_status = feature_provider->PopulateFeatureData(
      previous_time, current_time, &how_many_new_slices);
  if (feature_status != kTfLiteOk) {
    MicroPrintf("Feature generation failed");
    return;
  }
  previous_time += how_many_new_slices * kFeatureSliceStrideMs;
  // If no new audio samples have been received since last time, don't bother
  // running the network model.
  if (how_many_new_slices == 0) {
    return;
  }

  // Copy feature buffer to input tensor
  for (int i = 0; i < kFeatureElementCount; i++) {
    model_input_buffer[i] = feature_buffer[i];
  }

  // Run the model on the spectrogram input and make sure it succeeds.
  TfLiteStatus invoke_status = interpreter->Invoke();
  if (invoke_status != kTfLiteOk) {
    MicroPrintf("Invoke failed");
    return;
  }

  // Obtain a pointer to the output tensor
  TfLiteTensor* output = interpreter->output(0);

  int max_index = 0;
  for (int i = 0; i < kCategoryCount; i++) {
    if (output->data.int8[i] > output->data.int8[max_index]) {
      max_index = i;
    }
  }

  const char * label = kCategoryLabels[max_index];

  // Print the recognized label
  Serial.print("Recognized: ");
  Serial.print(label);
  Serial.print(" (");
  Serial.print(output->data.int8[max_index]);
  Serial.println(") ");
  return;


  // print the probabiliy scores
  // Serial.print("Scores: ");
  // for (int i = 0; i < kCategoryCount; i++) {
  //   Serial.print(output->data.int8[i]);
  //   Serial.print(" ");
  // }
  // Serial.println("");


  // Determine whether a command was recognized based on the output of inference
  const char* found_command = nullptr;
  uint8_t score = 0;
  bool is_new_command = true;
  TfLiteStatus process_status = recognizer->ProcessLatestResults(
      output, current_time, &found_command, &score, &is_new_command);
  if (process_status != kTfLiteOk) {
    MicroPrintf("RecognizeCommands::ProcessLatestResults() failed");
    return;
  }
  // Do something based on the recognized command. The default implementation
  // just prints to the error console, but you should replace this with your
  // own function for a real application.
  RespondToCommand(current_time, found_command, score, is_new_command);


  const uint32_t prof_end = millis();
  if (++prof_count > 10) {
    uint32_t elapsed = prof_end - prof_start;
    prof_sum += elapsed;
    if (elapsed < prof_min) {
      prof_min = elapsed;
    }
    if (elapsed > prof_max) {
      prof_max = elapsed;
    }
    if (prof_count % 300 == 0) {
      MicroPrintf("## time: min %dms  max %dms  avg %dms", prof_min, prof_max,
                  prof_sum / prof_count);
    }
  }
}
