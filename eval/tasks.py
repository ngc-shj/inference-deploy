"""Quality tasks for the model bake-off. Each task is pass/fail by an automatic check."""

import json

CODING = [
    {
        "id": "merge_intervals",
        "prompt": (
            "Write a Python function merge_intervals(intervals) that takes a list of "
            "[start, end] pairs and returns the merged, sorted list. Touching intervals "
            "merge. Return only one Python code block with the function, no tests."
        ),
        "tests": (
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,6],[1,2]]) == [[1,2],[5,6]]\n"
        ),
    },
    {
        "id": "parse_kv_typed",
        "prompt": (
            "Write a Python function parse_kv(line: str) -> dict[str, str] that parses "
            "'a=1; b=2;' into {'a': '1', 'b': '2'}. Strip whitespace around keys and values, "
            "ignore empty segments, and keep type hints on the signature. Return only one "
            "Python code block with the function, no tests."
        ),
        "tests": (
            "assert parse_kv('a=1; b=2;') == {'a': '1', 'b': '2'}\n"
            "assert parse_kv('') == {}\n"
            "assert parse_kv(' x = y ;;') == {'x': 'y'}\n"
            "import typing\n"
            "assert typing.get_type_hints(parse_kv)['return'] == dict[str, str]\n"
        ),
    },
    {
        "id": "bsearch_fix",
        "prompt": (
            "The following function should return the index of the first occurrence of "
            "target in a sorted list, or -1 if absent. It is buggy for empty lists and "
            "duplicates. Fix it and return only one Python code block with the corrected "
            "function.\n\n"
            "def first_index(xs, target):\n"
            "    lo, hi = 0, len(xs) - 1\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if xs[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid\n"
            "    return lo if xs[lo] == target else -1\n"
        ),
        "tests": (
            "assert first_index([], 3) == -1\n"
            "assert first_index([1,2,2,2,3], 2) == 1\n"
            "assert first_index([1,2,3], 4) == -1\n"
            "assert first_index([5], 5) == 0\n"
        ),
    },
    {
        "id": "lru_cache",
        "prompt": (
            "Write a Python class LRUCache(capacity: int) with get(key) and put(key, value). "
            "get returns -1 when the key is absent. put evicts the least recently used key "
            "when over capacity. Return only one Python code block with the class."
        ),
        "tests": (
            "c = LRUCache(2)\n"
            "c.put(1, 1); c.put(2, 2)\n"
            "assert c.get(1) == 1\n"
            "c.put(3, 3)\n"
            "assert c.get(2) == -1\n"
            "c.put(4, 4)\n"
            "assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4\n"
        ),
    },
    {
        "id": "rle_encode",
        "prompt": (
            "Write a Python function rle_encode(s: str) -> str that run-length encodes a "
            "string: 'aaabcc' becomes '3a1b2c'. An empty string gives ''. Return only one "
            "Python code block with the function."
        ),
        "tests": (
            "assert rle_encode('aaabcc') == '3a1b2c'\n"
            "assert rle_encode('') == ''\n"
            "assert rle_encode('z') == '1z'\n"
            "assert rle_encode('aaaaaaaaaaaa') == '12a'\n"
        ),
    },
    {
        "id": "topo_sort_cycle",
        "prompt": (
            "Write a Python function topo_sort(graph: dict[str, list[str]]) -> list[str] that "
            "returns a topological order where graph[node] lists the nodes that depend on it. "
            "Raise ValueError if the graph has a cycle. Return only one Python code block."
        ),
        "tests": (
            "order = topo_sort({'a': ['b'], 'b': ['c'], 'c': []})\n"
            "assert order.index('a') < order.index('b') < order.index('c')\n"
            "try:\n"
            "    topo_sort({'a': ['b'], 'b': ['a']})\n"
            "except ValueError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('cycle not detected')\n"
        ),
    },
]


def _lines(text):
    return [ln for ln in text.splitlines() if ln.strip()]


def _is_json_with_keys(text):
    try:
        obj = json.loads(text.strip())
    except ValueError:
        return False
    return isinstance(obj, dict) and {"name", "age"} <= obj.keys()


JAPANESE = [
    {
        "id": "jp_three_bullets",
        "prompt": "猫について、ちょうど3つの箇条書き（「- 」で始める）で答えてください。前置きや後書きは不要です。",
        "check": lambda t: len([ln for ln in _lines(t) if ln.startswith("- ")]) == 3
        and len(_lines(t)) == 3,
    },
    {
        "id": "jp_capital_kana_kanji",
        "prompt": "日本の首都名を一語で答えてください。句読点と記号は使わず、漢字のみで書いてください。",
        "check": lambda t: t.strip() == "東京",
    },
    {
        "id": "jp_polite_form",
        "prompt": "次の文を丁寧語（です・ます調）に書き直してください。「明日は雨だ。傘を持っていけ。」",
        "check": lambda t: "です" in t or "ます" in t,
    },
    {
        "id": "jp_length_limit",
        "prompt": "AIの利点を200字以内で説明してください。",
        "check": lambda t: 0 < len(t.strip()) <= 200,
    },
    {
        "id": "jp_json_only",
        "prompt": '次のJSONだけを出力してください（説明文は不要）: {"name": 文字列, "age": 数値} の形式で、架空の人物を1人。',
        "check": _is_json_with_keys,
    },
    {
        "id": "jp_forbidden_word",
        "prompt": "「りんご」という語を使わずに、果物を3つ挙げてください。",
        "check": lambda t: "りんご" not in t and len(t.strip()) > 0,
    },
    {
        "id": "jp_markdown_heading",
        "prompt": "見出しを「## 」で始め、その後に2段落の本文を書いてください。テーマは「睡眠の重要性」です。",
        "check": lambda t: t.lstrip().startswith("## ")
        and len([p for p in t.split("\n\n") if p.strip()]) >= 3,
    },
    {
        "id": "en_single_sentence",
        "prompt": "Answer in exactly one English sentence that ends with a period. Topic: why tests matter.",
        "check": lambda t: len(_lines(t)) == 1 and t.strip().endswith(".") and any(c.isascii() and c.isalpha() for c in t),
    },
    {
        "id": "jp_date_format",
        "prompt": "2026年12月12日を「YYYY/MM/DD」の形式で、数字と記号だけで答えてください。",
        "check": lambda t: t.strip() == "2026/12/12",
    },
    {
        "id": "jp_three_sentences",
        "prompt": "日本の四季について、ちょうど3文で説明してください。各文は「。」で終えてください。",
        "check": lambda t: t.strip().count("。") == 3 and t.strip().endswith("。"),
    },
    {
        "id": "jp_katakana_word",
        "prompt": "コンピュータを表す英語の単語を、カタカナ1語だけで答えてください。",
        "check": lambda t: t.strip() != "" and all(0x30A0 <= ord(c) <= 0x30FF or c == "ー" for c in t.strip()),
    },
    {
        "id": "jp_hiragana_only",
        "prompt": "漢字を一字も使わず、ひらがなだけで「今日は天気がいいですね。」という文を書いてください。",
        "check": lambda t: "てんき" in t and not any(0x4E00 <= ord(c) <= 0x9FFF for c in t),
    },
    {
        "id": "jp_csv_three_lines",
        "prompt": "CSV形式で、ヘッダ1行とデータ2行の計3行を出力してください。列名は name,score としてください。説明は不要です。",
        "check": lambda t: [ln.strip() for ln in _lines(t)][:1] == ["name,score"] and len(_lines(t)) == 3,
    },
    {
        "id": "jp_reverse_list",
        "prompt": "1から5までの数字を逆順に、カンマ区切りで、数字だけ答えてください。",
        "check": lambda t: t.strip() == "5,4,3,2,1",
    },
    {
        "id": "jp_apology_subject",
        "prompt": "取引先に納品遅延を謝罪するメールの件名を、1行で、敬語で書いてください。",
        "check": lambda t: len(_lines(t)) == 1 and ("お詫び" in t or "遅延" in t),
    },
    {
        "id": "jp_height_logic",
        "prompt": "A、B、Cの3人がいます。AはBより背が高いです。CはAより背が高いです。最も背が低いのは誰ですか。名前一人だけを答えてください。",
        "check": lambda t: t.strip() == "B",
    },
    {
        "id": "jp_multiplication",
        "prompt": "1234 × 56 の答えを、数字だけで答えてください。",
        "check": lambda t: t.strip() == str(1234 * 56),
    },
]
