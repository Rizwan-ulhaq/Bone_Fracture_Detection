"""Grad-CAM heatmaps showing the image regions behind a prediction."""
import cv2
import numpy as np
import tensorflow as tf


def make_gradcam(model, image: np.ndarray, last_conv_layer: str) -> np.ndarray:
    grad_model = tf.keras.Model(
        model.inputs,
        [model.get_layer(last_conv_layer).output, model.output])
    with tf.GradientTape() as tape:
        conv_output, prediction = grad_model(image)
        loss = prediction[:, 0]
    grads = tape.gradient(loss, conv_output)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap))
    return heatmap.numpy()


def overlay_heatmap(original: np.ndarray, heatmap: np.ndarray, alpha=0.4) -> np.ndarray:
    heatmap = cv2.resize(heatmap, (original.shape[1], original.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    return cv2.addWeighted(heatmap, alpha, original, 1 - alpha, 0)
