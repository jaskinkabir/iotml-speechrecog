import os
from .jutils import assert_dir, assert_file
from .savebestmetcallback import SaveDistillerCallback
import tf_keras
import tensorflow as tf

tf.raw_ops

class Distiller(tf_keras.Model):
    """
    Distillation model that takes a teacher model and a student model.
    The student model is trained to mimic the teacher model's outputs.
    """
    @classmethod
    def from_dir(
        cls,
        checkpoint_dir: str, # Base directory for checkpoints
        model_name: str,
        teacher_name: str,

    ):
        """
        Load a model from a directory. Assumes model files are in model_dir/model_name/
        """
        # Define the specific directory where this model's artifacts are stored
        model_subdir = os.path.join(checkpoint_dir, model_name)
        teacher_subdir = os.path.join(checkpoint_dir, teacher_name)
        assert_dir(model_subdir)
        assert_dir(teacher_subdir)
        
        teacher_path = os.path.join(model_subdir, f'{teacher_name}.keras')
        assert_file(teacher_path)
        teacher = tf_keras.models.load_model(teacher_path)
        
        student_path = os.path.join(model_subdir, f'{model_name}.keras')
        assert_file(student_path)
        student = tf_keras.models.load_model(student_path)
        
        return cls(
            teacher=teacher,
            student=student,
            model_name=model_name
        )
    
    def __init__(self, teacher: tf_keras.Model, student: tf_keras.Model, model_name: str = ''):
        super().__init__()
        self.teacher = teacher
        self.student = student
        self.model_name = model_name

    def call(self, inputs):
        teacher_outputs = self.teacher_model(inputs)
        student_outputs = self.student_model(inputs)
        return teacher_outputs, student_outputs

    def compile(
        self,
        optimizer,
        metrics,
        alpha,
        temperature,
        student_loss_fn = tf_keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        distiller_loss_fn = tf_keras.losses.KLDivergence(),
    ):
        self.student_loss_fn = student_loss_fn
        self.distiller_loss_fn = distiller_loss_fn
        self.alpha = alpha
        self.temperature = temperature
        super().compile(
            optimizer=optimizer,
            metrics=metrics,
            jit_compile=True,
        )
        
    def compute_loss(
        self,
        x=None,
        y=None,
        student_pred=None,
        sample_weight = None,
        allow_empty = False
    ):
        teacher_pred = self.teacher(x, training=False)
        student_loss = self.student_loss_fn(y, student_pred)
        
        distillation_loss = self.distiller_loss_fn(
            tf.nn.softmax(teacher_pred / self.temperature, axis=1),
            tf.nn.softmax(student_pred / self.temperature, axis=1)
        ) * (self.temperature ** 2)
        
        total_loss = self.alpha * student_loss + (1 - self.alpha) * distillation_loss
        return total_loss
    def call(self, inputs):
        student_outputs = self.student(inputs)
        return student_outputs
    def distill(self, callback_kwargs, fit_kwargs):
        """
        Fit the model.
        """
        # Create the callback
        save_callback = SaveDistillerCallback(
            model_name=self.model_name, # Already handled above
            **callback_kwargs
        )

        # Fit the model
        # The history object returned here is independent of the one managed by the callback
        hist_obj = self.fit(callbacks=[save_callback], **fit_kwargs)

        # Return the history object from model.fit for potential immediate use,
        # although the callback handles persistent saving.
        return hist_obj
        