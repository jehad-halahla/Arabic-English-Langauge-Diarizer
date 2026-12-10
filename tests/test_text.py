from csld.text import Word, resolve_neutral, switch_count, tag_words


def tags(s):
    return [(w.text, w.lang) for w in tag_words(s)]


def test_script_decides_language():
    assert tags("وهي إنها بتطلّع Layer أو طبقة جديدة") == [
        ("وهي", "ar"), ("إنها", "ar"), ("بتطلّع", "ar"), ("Layer", "en"), ("أو", "ar"), ("طبقة", "ar"), ("جديدة", "ar")]


def test_clitic_on_english_stem_is_english():
    # forms seen in the corpora: tatweel joiner, ArzEn '+', Mixat brackets, separate article
    assert tags("مع الـAssistant برة")[1] == ("الـAssistant", "en")
    assert tags("ال+faculty")[0] == ("ال+faculty", "en")
    assert tags("هذا هال[Ego] كان") == [("هذا", "ar"), ("هالEgo", "en"), ("كان", "ar")]
    assert tags("فال[quitting was never]")[0] == ("فالquitting", "en")
    assert tags("ماشي ال faculty نفسها") == [("ماشي", "ar"), ("الfaculty", "en"), ("نفسها", "ar")]


def test_markup_and_punctuation_are_removed():
    assert tags("يسمّونها بالإنقليزي (You have to recuse yourself)")[2:] == [
        ("You", "en"), ("have", "en"), ("to", "en"), ("recuse", "en"), ("yourself", "en")]
    assert tags("<UNK> أنا ، اه") == [("أنا", "ar"), ("اه", "ar")]
    assert tags("بس E-mail بيقراه")[1] == ("E-mail", "en")
    assert tags("طيب؟ ٢٠٢٤ ـ") == [("طيب", "ar"), ("٢٠٢٤", None)]


def test_arabic_script_loanword_counts_as_arabic():
    assert tags('زي "إيليفين" في Stranger Things.') == [
        ("زي", "ar"), ("إيليفين", "ar"), ("في", "ar"), ("Stranger", "en"), ("Things", "en")]


def test_neutral_words_take_their_neighbours_language():
    words = resolve_neutral(tag_words("بيقراه 89 مليون Follower 2024"))
    assert [w.lang for w in words] == ["ar", "ar", "ar", "en", "en"]
    assert resolve_neutral([Word("42", None)]) == [Word("42", None)]


def test_switch_count():
    assert switch_count(tag_words("I believe يعني")) == 1
    assert switch_count(tag_words("Okay طيب عندك هوايات معينة")) == 1
    assert switch_count(tag_words("طيب ممكن تقوليلنا")) == 0
