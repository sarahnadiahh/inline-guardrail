"""Source-preserving passage boundaries shared by PDF and web retrieval.

No topic names, expected answers, or classifier scores influence these spans.
"""
import re


ABBREVIATIONS = {'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'vs', 'etc',
                 'fig', 'no', 'vol', 'dept', 'inc', 'ltd', 'e.g', 'i.e', 'u.s', 'u.k'}


def sentence_spans(text):
    """Yield literal offsets, preserving initials, abbreviations and numbering."""
    start = 0
    for match in re.finditer(r'(?<=[.!?])\s+(?=(?:[\uE000-\uF8FF\u2022\u25a0\u25a1\u25cf\ufffd]\s*)?[A-Z0-9])', text):
        prefix = text[:match.start()]
        token = re.search(r'([\w.]+)[.!?]$', prefix)
        word = token[1].strip('.') if token else ''
        if prefix.endswith('.') and (word.lower() in ABBREVIATIONS
                                     or re.fullmatch(r'[A-Z]', word)
                                     or re.fullmatch(r'(?:[A-Z]\.)+[A-Z]?', word)
                                     or re.search(r'(?:^|\n)\s*\d+[.]$', prefix)):
            continue
        if text[start:match.start()].strip():
            yield start, match.start()
        start = match.end()
    if text[start:].strip():
        yield start, len(text)


def text_passages(text, max_words=180):
    """Create bounded, overlapping literal sentence/paragraph/section spans.

    PDF line wrapping is retained. HTML may supply paragraph breaks. Oversized
    sentences use word windows as a fallback; neighbouring sentences remain
    available for pronouns. Heading windows never cross a detected topic boundary.
    """
    result, seen = [], set()
    active_heading = None
    def add(start, end, kind):
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        excerpt = text[start:end]
        identity = (active_heading['start'] if active_heading else None, excerpt)
        if excerpt and 3 <= len(excerpt.split()) <= max_words and identity not in seen:
            seen.add(identity)
            passage = {'excerpt': excerpt, 'passage_kind': kind,
                       'source_start': start, 'source_end': end}
            if active_heading:
                passage.update(source_heading=active_heading['text'],
                               heading_start=active_heading['start'], heading_end=active_heading['end'])
            if active_heading and start >= active_heading['end']:
                model_text = active_heading['text'] + '\n' + excerpt
                if len(model_text.split()) <= max_words:
                    passage.update(model_text=model_text, source_heading=active_heading['text'],
                                   heading_start=active_heading['start'], heading_end=active_heading['end'],
                                   transformation='Literal section heading retained with a later source span; no entity rewriting.')
            result.append(passage)

    # Numbered headings, Markdown headings, and short standalone headings.
    # Wrapped prose lines are not interpreted as headings merely for being short.
    headings = []
    for line in re.finditer(r'(?m)^[^\r\n]+', text):
        value = line[0].strip()
        numbered = re.match(r'^\d{1,3}[.)]\s+[A-Z]', value)
        markdown = re.match(r'^#{1,6}\s+\S', value)
        isolated = (line.start() == 0 or re.search(r'\n[ \t]*\n[ \t]*$', text[:line.start()]))
        plain = (isolated and not re.search(r'[.!?;,]$', value) and
                 not re.fullmatch(r'[\d\W]+', value) and len(value.split()) <= 12)
        if len(value.split()) <= 16 and (numbered or markdown or plain):
            headings.append((line.start(), line.end()))
    sections = []
    if not headings or headings[0][0] > 0:
        sections.append((0, headings[0][0] if headings else len(text), None))
    sections.extend((start, headings[i + 1][0] if i + 1 < len(headings) else len(text), end)
                    for i, (start, end) in enumerate(headings))
    for start, end, heading_end in sections:
        active_heading = None
        if heading_end is not None:
            a, b = start, heading_end
            while a < b and text[a].isspace():
                a += 1
            while b > a and text[b - 1].isspace():
                b -= 1
            active_heading = {'text': text[a:b], 'start': a, 'end': b}
        add(start, end, 'section')
        # Keep a heading attached to the first factual sentence, including its
        # dates/identity, without treating the heading's punctuation as prose.
        body_start = heading_end if heading_end is not None else start
        spans = [(body_start + a, body_start + b) for a, b in sentence_spans(text[body_start:end])]
        if heading_end is not None and spans:
            spans[0] = (start, spans[0][1])
        for i, (a, b) in enumerate(spans):
            if i and re.match(r'\s*(?:he|she|it|they|his|her|their|its|this|these|those)\b', text[a:b], re.I):
                a = spans[i - 1][0]
            for width in (1, 2, 3, 4, 5):
                if i + width <= len(spans):
                    add(a, spans[i + width - 1][1], 'sentence_window')
        # Blank-line paragraphs are useful in HTML-derived text and reports.
        for paragraph in re.finditer(r'\S(?:[^\n]|\n(?![ \t]*\n))*', text[start:end]):
            add(start + paragraph.start(), start + paragraph.end(), 'paragraph')
        # Ensure very long prose remains searchable without dropping its tail.
        words = list(re.finditer(r'\S+', text[start:end]))
        for i in range(0, len(words), max(1, max_words - min(40, max_words // 3))):
            stop = min(i + max_words, len(words))
            add(start + words[i].start(), start + words[stop - 1].end(), 'text_window')
            if stop == len(words):
                break
    return result
