from arabic_llm.checks import has_foreign_script, is_unfinished, unsupported_numbers


def test_unsupported_numbers_treats_arabic_and_latin_digits_as_equal():
    assert unsupported_numbers("قتل ٢٥ شخصا", "مقتل 25 شخصا") == set()
    assert unsupported_numbers("قتل 30 شخصا عام 2018", "مقتل 25 شخصا عام 2018") == {"30"}


def test_foreign_script_and_unfinished_sentences():
    assert has_foreign_script("و 冻结ت أموالهم")
    assert not has_foreign_script("جائزة Nobel لعام 2018")
    assert is_unfinished("أعلنت الوزارة عن")
    assert not is_unfinished("أعلنت الوزارة عن القرار.")
