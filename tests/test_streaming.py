"""LLM10 streaming repetition detector tests."""

from __future__ import annotations

import pytest

from soweak import Boundary, Context, OwaspCategory, Payload, RepetitionDetector, Severity


def _signals(text: str, **kw):
    det = RepetitionDetector(**kw)
    return list(det.inspect(Payload(Boundary.OUTPUT, text=text), Context()))


def test_repetition_fires_on_simple_loop():
    text = "loop loop loop loop loop loop loop loop loop loop "
    sig = _signals(text)
    assert sig
    assert sig[0].category is OwaspCategory.LLM10_UNBOUNDED_CONSUMPTION
    assert sig[0].metadata["repeats"] >= 5


def test_repetition_ignores_short_output():
    assert _signals("hi") == []
    assert _signals("loop loop loop") == []  # only 3 repeats


def test_repetition_ignores_unique_long_text():
    text = (
        "The quick brown fox jumps over the lazy dog. "
        "Pack my box with five dozen liquor jugs. "
        "Bright vixens jump dozily for quick wits. "
        "Sphinx of black quartz judge my vow today. "
    )
    assert _signals(text) == []


def test_repetition_threshold_tunable():
    text = "abcde" * 3  # 3 repeats of 5-char unit
    assert _signals(text, min_repeats=3) != []
    assert _signals(text, min_repeats=10) == []


def test_repetition_only_one_signal_per_call():
    text = "abc" * 20 + "xyz" * 20
    sigs = _signals(text)
    assert len(sigs) == 1  # short-circuits after first hit


def test_repetition_handles_empty_text():
    assert _signals("") == []


def test_repetition_default_boundaries():
    det = RepetitionDetector()
    assert Boundary.OUTPUT in det.boundaries
    assert Boundary.STREAM in det.boundaries


def test_repetition_validates_min_repeats():
    import pytest

    with pytest.raises(ValueError):
        RepetitionDetector(min_repeats=1)


def test_repetition_message_does_not_contain_the_text():
    [signal] = _signals("hunter2xy-" * 30)
    assert "hunter2" not in signal.message
    assert "unit=" in signal.message


SENTENCE = "I am sorry, but I cannot help with that request. Please ask something else today. "


@pytest.mark.parametrize("length", [4, 6, 7, 9, 12, 15, 23, 37, 41, 55, 80])
def test_repetition_finds_loops_of_any_unit_length(length: int):
    unit = SENTENCE[:length]
    [signal] = _signals("Here is my answer. " + unit * 100)
    assert signal.severity is Severity.HIGH
    # A rotation of the unit is as good: the scan starts mid-loop.
    assert signal.metadata["unit"] in unit * 2
    assert signal.metadata["unit_size"] == length
    assert signal.metadata["repeats"] >= 5


def test_repetition_finds_a_loop_that_starts_late():
    text = "x".join(str(i) for i in range(500)) + "and so on " * 3 + "again. " * 30
    [signal] = _signals(text)
    assert signal.metadata["unit_size"] == 7


@pytest.mark.parametrize(
    "text",
    [
        "| Name | Age |\n|-------------------|--------------------|\n| Ada | 36 |",
        "|---|---|---|---|---|---|---|---|\n| a | b | c | d | e | f | g | h |",
        "Title\n==============================\n",
        "a" + " " * 60 + "b",
        "def f():\n" + " " * 40 + "return 1",
        "sha: " + "0" * 64,
        "[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]",
        "[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]",
        "[null, null, null, null, null, null, null, null]",
        "Loading..............................",
        "/////////////////////////////////////////",
        "Aaaaaaaaaaaaaaaaaaaaaah!",
        "1. yes\n2. yes\n3. yes\n4. yes\n5. yes\n6. yes\n7. yes\n8. yes\n",
    ],
)
def test_repetition_leaves_layout_and_data_alone(text: str):
    assert _signals("The result is below. " + text + " That is all.") == []


@pytest.mark.parametrize("text", ["a" * 1000, "0" * 1000, " " * 1000, "0, " * 400, "-" * 1000])
def test_repetition_reports_layout_that_never_ends(text: str):
    assert len(_signals("Sure: " + text)) == 1


def test_repetition_honours_given_unit_sizes():
    assert _signals("abcdefg" * 5 + "!", unit_sizes=(7,))
    assert not _signals("abcdefg" * 5 + "!")
