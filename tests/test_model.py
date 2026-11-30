from bonefracture.model import build_custom_cnn


def test_custom_cnn_output_shape():
    model = build_custom_cnn()
    assert model.output_shape == (None, 1)
    assert model.input_shape == (None, 224, 224, 3)
