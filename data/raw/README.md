# Raw Data

The original notebook loads MNIST directly from Keras:

```python
from keras.datasets import mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
```

In this updated production version, `src/data_loader.py` first tries to use the same Keras MNIST source. If TensorFlow/Keras is not installed or the MNIST download is unavailable, the loader automatically falls back to scikit-learn's built-in handwritten digits dataset and resizes the images to 28 x 28.

This fallback is included so the Streamlit app can run directly without requiring a separate raw dataset file or a manual training step.

If you later provide CSV/image raw files, place them in this folder and update `src/data_loader.py` accordingly.
