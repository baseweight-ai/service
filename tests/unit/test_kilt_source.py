from corpora.kilt import page_id


def test_page_id_is_the_wikipedia_id_of_a_raw_knowledge_source_line():
    line = (
        b'{"_id": "290", "wikipedia_id": "290", "wikipedia_title": "A",'
        b' "text": ["A\\n", "A is the first letter.\\n"]}\n'
    )
    assert page_id(line) == "290"
