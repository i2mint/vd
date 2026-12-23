"""An overlap as large as the chunk would never advance: it is refused."""

import pytest

from vd.text import chunk_documents, chunk_text

BY_SIZE = [{"strategy": "words"}, {"strategy": "chars", "preserve_sentences": False}]


@pytest.mark.parametrize("how", BY_SIZE)
@pytest.mark.parametrize("overlap", [3, 4])
def test_an_overlap_not_smaller_than_the_chunk_is_refused(how, overlap):
    with pytest.raises(ValueError, match="overlap .* must be smaller than chunk_size"):
        chunk_text("one two three four five", 3, overlap=overlap, **how)


@pytest.mark.parametrize("how", BY_SIZE)
def test_a_smaller_overlap_works(how):
    chunks = chunk_text("a b c d e f", 3, overlap=2, **how)
    assert chunks[0] in ("a b c", "a b") and len(chunks) > 3


def test_strategies_that_do_not_step_by_size_are_unchanged():
    text = "One. Two. Three."
    assert chunk_text(text, 5, strategy="sentences") == ["One.", "Two.", "Three."]
    assert chunk_text(text, 5) == chunk_text(text, 5, overlap=50)
    assert chunk_text(text, 5, strategy="paragraphs") == [text]


def test_documents_say_so_too():
    with pytest.raises(ValueError, match="must be smaller"):
        list(chunk_documents([("d", "one two three")], 2, overlap=2, strategy="words"))


def test_a_blank_text_has_no_words_whatever_the_sizes():
    assert chunk_text("  \n", 2, overlap=5, strategy="words") == []
