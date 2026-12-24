"""Reference tests: compare the chapter's code with trusted implementations or hand values."""


def test_tiny_example_matches_hand_calculation(chapter):
    """The tiny example gives the value worked out by hand."""
    assert float(chapter["tiny"].sum()) == 6.0  # TODO(fill): test the chapter's real example
