import tensorflow as tf
import keras
from keras import layers
import numpy as np
import pandas as pd
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

@keras.saving.register_keras_serializable(package="Custom")
class MCGaussianNoise(tf.keras.layers.GaussianNoise):
    def call(self, inputs, training=None):
        return super().call(inputs, training=True)
    
@keras.saving.register_keras_serializable(package="Custom")
class MCDropout(tf.keras.layers.Dropout):
    def call(self, inputs, training=None):
        return super().call(inputs, training=True)
    
@keras.saving.register_keras_serializable(package="Custom")
class MahalanobisOutput(layers.Layer):
    def __init__(self, num_classes, embedding_dim, **kwargs):
        super(MahalanobisOutput, self).__init__(**kwargs)
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

    def build(self, input_shape):
        self.centers = self.add_weight(
            name='prototypes',
            shape=(self.num_classes, self.embedding_dim),
            initializer='glorot_uniform',
            trainable=True
        )
        self.inverse_sigma = self.add_weight(
            name='inverse_sigma',
            shape=(self.num_classes, self.embedding_dim),
            initializer='ones',
            trainable=True
        )
        super(MahalanobisOutput, self).build(input_shape)

    def call(self, inputs):
        x = tf.expand_dims(inputs, 1)          
        mu = tf.expand_dims(self.centers, 0)   
        sigma = tf.expand_dims(self.inverse_sigma, 0) 
        
        squared_diff = tf.square(x - mu)
        sigma_clean = tf.math.softplus(sigma) + 1e-5
        
        weighted_dist = tf.multiply(squared_diff, sigma_clean)
        mahalanobis_sq = tf.reduce_sum(weighted_dist, axis=2)
        
        scaler = tf.math.rsqrt(tf.cast(self.embedding_dim, tf.float32))
        return tf.nn.softmax(-mahalanobis_sq * scaler)

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_classes": self.num_classes,
            "embedding_dim": self.embedding_dim,
        })
        return config

def fast_jsma(model, x_input, target_class, theta=0.5, max_iters=100, feature_min=0.0, feature_max=15.0):
    """
    Executes FastJSMA on a single patient profile.
    """
    x_adv = np.copy(x_input).astype(np.float32)
    
    print(f"\n--- Starting FastJSMA Attack ---")
    print(f"Targeting Class: {target_class}")
    
    for i in range(max_iters):
        # Check current prediction
        x_tensor = tf.convert_to_tensor(x_adv.reshape(1, len(x_adv), 1), dtype=tf.float32)
        predictions = model(x_tensor).numpy()[0]
        current_class = np.argmax(predictions)
        
        if current_class == target_class:
            print(f"Success! Model fooled in {i} iterations.")
            print(f"Final Probabilities: {np.round(predictions, 3)}")
            return x_adv, True
        
        # Calculate Gradients using GradientTape
        x_tensor = tf.convert_to_tensor(x_adv.reshape(1, len(x_adv), 1), dtype=tf.float32)
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x_tensor)
            preds = model(x_tensor)
            
            target_prob = preds[0, target_class]
            other_probs = tf.reduce_sum(preds) - target_prob
            
        # Extract gradients (Jacobian)
        grad_target = tape.gradient(target_prob, x_tensor).numpy().flatten()
        grad_other = tape.gradient(other_probs, x_tensor).numpy().flatten()
        
        # Calculate Saliency Map
        saliency_scores = np.zeros_like(x_adv)
        
        for feature_index in range(len(x_adv)):
            # Find a feature that INCREASES the target prob (grad_target > 0) and DECREASES all other probs (grad_other < 0)
            if grad_target[feature_index] > 0 and grad_other[feature_index] < 0:
                # The score is how strongly it satisfies both conditions
                saliency_scores[feature_index] = grad_target[feature_index] * abs(grad_other[feature_index])
            else:
                saliency_scores[feature_index] = 0.0
                
        # Find the microRNA with the highest saliency score
        best_feature = np.argmax(saliency_scores)
        
        if saliency_scores[best_feature] == 0:
            print("Attack failed: No viable features left to perturb without breaking bounds.")
            break
            
        # Apply perturbation (add theta) and clip to biological limits
        x_adv[best_feature] = np.clip(x_adv[best_feature] + theta, feature_min, feature_max)
        
    print(f"Attack failed: Reached maximum iterations ({max_iters}).")
    return x_adv, False

if __name__ == "__main__":
    print("Loading Data and Model...")
    data = pd.read_csv('data/sorted.csv', index_col=0)
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values
    
    npz_file = np.load('result/baselines/miRNA_OOD_probs_comb0_OURS.npz')
    
    selected_features = npz_file['fold_1_features']
    
    X = X[:, selected_features]
    
    global_min = np.min(X)
    global_max = np.max(X)
    
    model_path = 'result/saved_models/miRNA_comb0_fold1_OURS.keras'
    model = tf.keras.models.load_model(
        model_path, 
        custom_objects={
            'MCGaussianNoise': MCGaussianNoise,
            'MCDropout': MCDropout,
            'MahalanobisOutput': MahalanobisOutput
        }
    )
    
    patient_idx = 0
    original_patient = X[patient_idx]
    true_label = int(y[patient_idx])
    
    initial_preds = model.predict(original_patient.reshape(1, len(original_patient), 1), verbose=0)[0]
    initial_class = np.argmax(initial_preds)
    
    print(f"Original True Label: {true_label}")
    print(f"Model Initial Prediction: {initial_class}")
    print(f"Initial Probabilities: {np.round(initial_preds, 3)}")
    
    target_class = 1 if initial_class == 0 else 0 
    
    hacked_patient, success = fast_jsma(
        model=model, 
        x_input=original_patient, 
        target_class=target_class, 
        theta=4.0,             
        max_iters=500,         
        feature_min=global_min, 
        feature_max=global_max
    )
    
    if success:
        np.savetxt("adversarial_patient_0.csv", hacked_patient.reshape(1, -1), delimiter=",")
        print("\nSaved hacked patient profile to 'adversarial_patient_0.csv'")