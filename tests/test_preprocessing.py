from src.preprocessing import (
    is_valid_image,
)


def test_valid_image_extension():
    assert is_valid_image(
        "lion.jpg"
    )


def test_invalid_image_extension():
    assert not is_valid_image(
        "document.pdf"
    )
