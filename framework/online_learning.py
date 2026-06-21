import numpy as np
import tensorflow as tf

class OnlineLearningFramework:
    """
    Simulates online learning updates for PdM models.
    Manages an online buffer, triggers training when buffer is full,
    and updates weights incrementally to adapt to new operating conditions.
    """
    def __init__(self, model, buffer_size=100, learning_rate=0.0001):
        self.model = model
        self.buffer_size = buffer_size
        self.learning_rate = learning_rate
        self.X_buffer = []
        self.y_buffer = []
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    def ingest_sample(self, X_sample, y_sample):
        """
        Ingest a single sequence window and actual RUL outcome.
        Triggers online fine-tuning if buffer size is reached.
        """
        self.X_buffer.append(X_sample)
        self.y_buffer.append(y_sample)
        
        triggered = False
        metrics = None
        
        if len(self.X_buffer) >= self.buffer_size:
            triggered = True
            metrics = self._fine_tune_step()
            # Clear buffer
            self.X_buffer = []
            self.y_buffer = []
            
        return {
            "buffered_samples": len(self.X_buffer),
            "triggered_update": triggered,
            "metrics": metrics
        }

    def _fine_tune_step(self):
        """
        Perform a single gradient update on the buffered batch.
        """
        X_batch = np.array(self.X_buffer)
        y_batch = np.array(self.y_buffer, dtype=np.float32)
        
        with tf.GradientTape() as tape:
            predictions = self.model(X_batch, training=True)
            loss = tf.reduce_mean(tf.square(predictions - y_batch))
            
        gradients = tape.gradient(loss, self.model.trainable_variables)
        # Apply clipping to prevent gradient explosion during stream fine-tuning
        clipped_gradients = [tf.clip_by_value(g, -1.0, 1.0) for g in gradients]
        self.optimizer.apply_gradients(zip(clipped_gradients, self.model.trainable_variables))
        
        return {
            "fine_tune_loss": float(loss.numpy())
        }
