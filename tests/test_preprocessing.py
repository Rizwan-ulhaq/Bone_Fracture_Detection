import numpy as np

from bonefracture.preprocessing import apply_clahe, preprocess_array


def test_clahe_preserves_shape():
    gray = np.random.randint(0, 255, (200, 200), dtype=np.uint8)
    assert apply_clahe(gray).shape == gray.shape


def test_preprocess_array_shape():
    image = np.random.randint(0, 255, (300, 260, 3), dtype=np.uint8)
    batch = preprocess_array(image)
    assert batch.shape == (1, 224, 224, 3)
    assert batch.min() >= 0.0 and batch.max() <= 1.0
