"""Page-preserving extraction and passage retrieval for local PDF checks."""
import io
import math
import re
import unicodedata
from collections import Counter
from pypdf import PdfReader
from evidence_passages import text_passages, sentence_spans
from source_names import source_name_aliases, normalize_source_names, unresolved_source_names

MAX_BYTES = 12 * 1024 * 1024
STOP = set('a an the is are was were be been of to in on at for and or with this that it its as by from does do what which how explain'.split())
BULLET = r'[\uE000-\uF8FF\u2022\u25a0\u25a1\u25cf]'
LIGATURES = str.maketrans({'\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl',
                          '\ufb03': 'ffi', '\ufb04': 'ffl', '\ufb05': 'st', '\ufb06': 'st'})


def normalize_slide_text(text):
    """Remove extraction artifacts without paraphrasing or changing numbers/negation."""
    # Repair typographic ligatures without NFKC's changes to superscripts/numbers.
    text = unicodedata.normalize('NFC', text).translate(LIGATURES)
    text = re.sub(r'[\uE000-\uF8FF\u2022\u25a0\u25a1\u25cf\ufffd]', ' ', text)
    text = text.replace('\u00ad', '')
    return ' '.join(text.split())


def slide_body(page, pages):
    """Return a literal body span; keep original page text for audit/display.

    Only remove a repeated numbered first-line header and a matching boundary
    page label when the document demonstrates that footer convention.
    """
    text = page['text']
    lines = list(re.finditer(r'[^\r\n]+', text))
    nonempty = [m for m in lines if m.group().strip()]
    if not nonempty:
        return text
    starts = Counter(p['text'].strip().splitlines()[0].strip()
                     for p in pages if p['text'].strip())
    first = nonempty[0].group().strip()
    start, end = 0, len(text)
    if (starts[first] >= 3 and starts[first] >= len(pages) / 2
            and re.match(r'^\d+\.\s+\S', first)):
        start = nonempty[0].end()
    footers = sum(bool(p['text'].strip()) and
                  p['text'].strip().splitlines()[-1].strip() == str(p['page']) for p in pages)
    if (footers >= 3 and footers >= len(pages) / 2
            and nonempty[-1].group().strip() == str(page['page'])):
        end = nonempty[-1].start()
    return text[start:end].strip()


def acronym_passages(text):
    """Serialize explicit acronym lists, retaining the literal source span.

    No knowledge lookup or answer-dependent rewriting: all list items must be
    short noun labels, and their initials must match the heading exactly.
    """
    lines = list(re.finditer(r'[^\r\n]+', text))
    for index, line in enumerate(lines):
        heading = re.sub(r'^\s*' + BULLET + r'\s*', '', line.group()).strip()
        match = re.fullmatch(r'(?:[A-Z]{2,8}:\s*)?([A-Z]{2,8})(?:\s+[Ii]nterface)?\s*:?', heading)
        if not match:
            continue
        items = []
        end = line.end()
        for following in lines[index + 1:]:
            item_match = re.fullmatch(r'\s*' + BULLET + r'\s*([A-Za-z][A-Za-z -]{0,60})\s*', following.group())
            if not item_match:
                if re.match(r'\s*' + BULLET, following.group()):
                    items = []
                break
            item = item_match[1].strip()
            if (len(item.split()) > 6 or re.search(
                    r'\b(?:not|no|never|only|except|without|may|might|must|can|cannot|is|are|was|were|and|or)\b', item, re.I)):
                items = []
                break
            items.append(item)
            end = following.end()
        if (2 <= len(items) <= 8 and ''.join(item[0].upper() for item in items) == match[1]):
            expansion = ', '.join(items[:-1]) + (', and ' if len(items) > 2 else ' and ') + items[-1]
            yield {'excerpt': text[line.start():end].strip(),
                   'model_text': f'{match[1]} stands for {expansion}.',
                   'acronym': match[1], 'expansion_items': items,
                   'passage_kind': 'acronym_list',
                   'transformation': 'Acronym heading plus bullet list; exact initials match.'}


def extract_pages(data):
    if not data.startswith(b'%PDF-') or len(data) > MAX_BYTES:
        raise ValueError('Choose a valid PDF no larger than 12 MB.')
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError('Use an unencrypted PDF.')
        if len(reader.pages) > 150:
            raise ValueError('This demo supports up to 150 PDF pages.')
        pages = []
        for index, page in enumerate(reader.pages, 1):
            contents = page.get_contents()
            if contents is not None and len(contents.get_data()) > 8 * 1024 * 1024:
                raise ValueError('A page is too complex. Export a smaller PDF.')
            pages.append({'page': index, 'text': (page.extract_text() or '').strip()})
            if sum(len(p['text']) for p in pages) > 1_000_000:
                raise ValueError('Too much text. Upload a shorter slide deck.')
    except ValueError:
        raise
    except Exception as error:
        raise ValueError('Cannot read this PDF. Export it again without encryption.') from error
    if not any(p['text'] for p in pages):
        raise ValueError('No readable text found. Scanned/image-only slides need OCR; this demo does not read diagrams.')
    return pages


def adjacent_page_passages(pages, max_words=220):
    """Join adjacent topic continuations or an explicit caller/callee transition.

    Keep each source excerpt/page separately. A shared document header or page
    number is not a topic match. No classifier outcome triggers this operation.
    """
    stems = Counter()
    for page in pages:
        lines = [line.strip() for line in page['text'].splitlines() if line.strip()]
        match = re.fullmatch(r'(.+\S)\s+(\d+)', lines[0]) if lines else None
        if match and match[2] == str(page['page']):
            stems[match[1]] += 1
    def heading(page):
        lines = [line.strip() for line in slide_body(page, pages).splitlines() if line.strip()]
        while lines and lines[0] == str(page['page']):
            lines.pop(0)
        if lines:
            match = re.fullmatch(r'(.+\S)\s+(\d+)', lines[0])
            if (match and match[2] == str(page['page']) and
                    stems[match[1]] >= max(3, len(pages) / 2)):
                lines.pop(0)
        value = normalize_slide_text(lines[0]).strip() if lines else ''
        is_function = bool(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*\(\)', value))
        return value.casefold() if (2 <= len(value.split()) <= 16 or is_function) and not value.endswith('?') else ''
    for first, second in zip(pages, pages[1:]):
        first_heading, second_heading = heading(first), heading(second)
        call_transition = False
        if (re.fullmatch(r'[a-z_][a-z0-9_]*\(\)', first_heading) and
                re.fullmatch(r'[a-z_][a-z0-9_]*\(\)', second_heading) and first_heading != second_heading):
            target = re.escape(second_heading)
            body = normalize_slide_text(slide_body(first, pages))
            call_transition = bool(re.search(
                r'(?<!\w)' + target + r'\s*(?:(?:is|gets)\s+)?called\b|'
                r'\b(?:calls?|invokes?)\s+' + target + r'(?!\w)', body, re.I))
        if (second['page'] != first['page'] + 1 or not first_heading or
                not (first_heading == second_heading or call_transition)):
            continue
        sources = [{'page': p['page'], 'excerpt': slide_body(p, pages)} for p in (first, second)]
        if sum(len(s['excerpt'].split()) for s in sources) > max_words:
            continue
        excerpt = '\n\n'.join(f"[PDF page {s['page']}]\n{s['excerpt']}" for s in sources)
        yield {'page': first['page'], 'pages': [s['page'] for s in sources],
               'excerpt': excerpt, 'source_passages': sources,
               'required_functions': sorted({v for v in (first_heading, second_heading)
                                             if re.fullmatch(r'[a-z_][a-z0-9_]*\(\)', v)}),
               'source_call_edge': [first_heading, second_heading] if call_transition else None,
               'passage_kind': 'page_continuation',
               'transformation': ('Bounded adjacent caller/callee pages linked by an explicit source call; all source excerpts retained.'
                                  if call_transition else 'Bounded adjacent pages with the same slide heading; all source excerpts retained.')}


def chunks_for_pages(pages):
    chunks = []
    for original in pages:
        page = {**original, 'text': slide_body(original, pages)}
        body_offset = original['text'].find(page['text'])
        for passage in text_passages(page['text']):
            passage['source_start'] += body_offset
            passage['source_end'] += body_offset
            if 'heading_start' in passage:
                passage['heading_start'] += body_offset
                passage['heading_end'] += body_offset
            chunks.append({'page': page['page'], **passage})
        for passage in acronym_passages(page['text']):
            chunks.append({'page': page['page'], **passage})
            # Gemini may return one factual claim per letter. Preserve those
            # source relationships as separate passages, independent of its answer.
            counts = Counter(passage['acronym'])
            for letter, item in zip(passage['acronym'], passage['expansion_items']):
                if counts[letter] == 1:
                    chunks.append({'page': page['page'], **passage,
                        'letter': letter,
                        'model_text': f"The letter {letter} in the acronym {passage['acronym']} represents {item}.",
                        'passage_kind': 'acronym_letter',
                        'transformation': 'Letter-to-item relation from the ordered source list; exact initials match.'})
        words = list(re.finditer(r'\S+', page['text']))
        for start in range(0, len(words), 70):
            stop = min(start + 90, len(words))
            chunks.append({'page': page['page'], 'excerpt': page['text'][words[start].start():words[stop - 1].end()]})
            if stop == len(words):
                break
        # Keep literal sentence spans as additional candidates. Long narrative
        # chunks can obscure a short fact; retain wider chunks for context too.
        for start, end in sentence_spans(page['text']):
            excerpt = page['text'][start:end].strip()
            plain = normalize_slide_text(excerpt)
            if (8 <= len(plain.split()) <= 90
                    and not re.match(r'^(?:he|she|it|they|this|these|those|his|her|their|its)\b', plain, re.I)
                    and not any(c['page'] == page['page'] and c['excerpt'] == excerpt for c in chunks)):
                chunks.append({'page': page['page'], 'excerpt': excerpt, 'passage_kind': 'sentence'})
        # A self-contained definition can be obscured by unrelated slide headings.
        # Preserve its literal source span; never invent a subject for pronoun bullets.
        bullets = list(re.finditer(r'(?m)^[ \t]*[\uE000-\uF8FF\u2022\u25a0\u25a1\u25cf][ \t]*', page['text']))
        for index, bullet in enumerate(bullets):
            end = bullets[index + 1].start() if index + 1 < len(bullets) else len(page['text'])
            excerpt = page['text'][bullet.end():end].strip()
            if (re.match(r'[A-Za-z][A-Za-z -]{0,70}:\s+\S', excerpt)
                    and not re.match(r'(?:it|they|this|these|those|he|she):', excerpt, re.I)
                    and len(excerpt.split()) <= 90
                    and not any(c['page'] == page['page'] and c['excerpt'] == excerpt for c in chunks)):
                chunks.append({'page': page['page'], 'excerpt': excerpt, 'passage_kind': 'definition_bullet'})
    # A repeated running title can establish the document's subject when a
    # section uses pronouns. Keep only literal boundary text from the same page.
    boundaries = {}
    counts = Counter()
    for page in pages:
        lines = [m for m in re.finditer(r'[^\r\n]+', page['text']) if m[0].strip()]
        values = []
        for line in ([lines[0], lines[-1]] if lines else []):
            value = line[0].strip()
            if (2 <= len(value.split()) <= 16 and re.search(r'[A-Za-z]', value)
                    and not re.search(r'copyright|all rights|https?://|www\.|@|\u00a9', value, re.I)
                    and not re.search(r'[.!?;]$', value)):
                start = line.start() + len(line[0]) - len(line[0].lstrip())
                values.append({'text': value, 'source_start': start, 'source_end': start + len(value)})
        boundaries[page['page']] = values
        counts.update({v['text'] for v in values})
    for chunk in chunks:
        context = [v for v in boundaries[chunk['page']] if counts[v['text']] >= max(3, len(pages) / 2)
                   and normalize_slide_text(v['text']) not in normalize_slide_text(chunk.get('model_text', chunk['excerpt']))]
        model_text = '\n'.join([v['text'] for v in context] + [chunk.get('model_text', chunk['excerpt'])])
        if context and len(model_text.split()) <= 200:
            chunk.update(model_text=model_text, source_context=context,
                         transformation=(chunk.get('transformation', '') +
                             ' Literal repeated header/footer retained from the same source page.').strip())
    chunks.extend(adjacent_page_passages(pages))
    return chunks


def tokens(text):
    return [w for w in re.findall(r'[^\W_]+', text.lower()) if w not in STOP]


def topic_words(text):
    text = re.sub(r'\bmulti[ -]modal\b', 'multimodal', text, flags=re.I)
    # Conservative plural matching for retrieval only. Never edit source text or
    # the claim sent to the classifier (e.g. counts and agreement stay intact).
    def singular(word):
        if len(word) <= 3 or word in ('news', 'series', 'species', 'status', 'virus', 'campus', 'focus', 'corpus', 'census', 'bonus'):
            return word
        if word.endswith(('ches', 'shes', 'xes', 'sses', 'zzes')):
            return word[:-2]
        if word.endswith('s') and not word.endswith(('ss', 'is', 'ous')):
            return word[:-1]
        return word
    return [singular(w) for w in tokens(text)]


ACRONYM_PATTERN = re.compile(r'\b([A-Za-z][A-Za-z-]*(?:\s+[A-Za-z][A-Za-z-]*){0,10})\s*\(([A-Z]{2,8})\)')


def acronym_expansion(prefix, acronym):
    words = re.findall(r'[A-Za-z-]+', prefix)[-len(acronym):]
    if len(words) == len(acronym) and ''.join(w[0].upper() for w in words) == acronym:
        return tuple(topic_words(' '.join(words)))
    return None


def document_acronyms(pages):
    """Only aliases explicitly expanded in this document may be normalized."""
    aliases = set()
    for page in pages:
        for match in ACRONYM_PATTERN.finditer(normalize_slide_text(page['text'])):
            expansion = acronym_expansion(match[1], match[2])
            if expansion:
                aliases.add((match[2], expansion))
    return aliases


def normalize_verified_acronyms(claim, aliases):
    def replace(match):
        expansion = acronym_expansion(match[1], match[2])
        return match[1] if expansion and (match[2], expansion) in aliases else match[0]
    return ACRONYM_PATTERN.sub(replace, claim)


def coverage_topic(claim):
    """Extract the topic after a coverage verb, independent of the introductory wording."""
    # Handle the opposite direction of category membership too: "X is a type
    # of interface" and "One type of interface is X" have the same topic.
    # This affects retrieval only. The original claim still goes to NLI.
    forward = re.fullmatch(
        r'(?:the )?([A-Za-z-]+(?:\s+[A-Za-z-]+){0,7}(?:\s*\([A-Z]{2,8}\))?)'
        r'\s+(?:is|are)\s+(?:a|an)\s+(?:type|kind|category)\s+of\s+'
        r'(?:an?\s+)?(?:interface|prototype|system)s?'
        r'(?:\s+(?:listed|covered|discussed)\s+in\s+(?:the\s+)?(?:lecture|course|slides))?\.?',
        claim.strip(), re.I)
    if forward:
        subject = forward[1]
        acronym = re.fullmatch(r'(.+?)\s*\(([A-Z]{2,8})\)', subject)
        if acronym and ''.join(w[0].upper() for w in re.findall(r'[A-Za-z]+', acronym[1])) == acronym[2]:
            subject = acronym[1]
        if not re.search(r'\b(?:not|never|only|always|must|can|cannot|will|without|no)\b', subject, re.I):
            return topic_words(subject)
    membership = re.fullmatch(
        r'One (?:type|kind) of (?:interface|prototype|system) is (?:the |an? )?'
        r'([A-Za-z-]+(?:\s+[A-Za-z-]+){0,7})\.?', claim.strip(), re.I)
    if membership and not re.search(
            r'\b(?:not|never|only|always|must|can|cannot|will|without)\b', membership[1], re.I):
        return topic_words(membership[1])
    match = re.fullmatch(r'(.+?)\b(?:includes?|covers?|describe[sd]?|discuss(?:es)?|will learn)\s+(.+?)\.?', claim.strip(), re.I)
    if not match:
        return []
    if not re.search(r'\b(?:lecture|course|slides?|interfaces?|topics?|types?|kinds?|we)\b', match[1], re.I):
        return []
    topic = topic_words(re.sub(r'\s*\([A-Z]{2,8}\)', '', match[2]))
    return topic if 1 <= len(topic) <= 8 else []


def direct_topic_match(claim, excerpt):
    """Prefer explicit coverage of the named topic, without changing its verdict."""
    topic = coverage_topic(claim)
    if not topic:
        return False
    words = topic_words(excerpt)
    return any(words[index:index + len(topic)] == topic for index in range(len(words) - len(topic) + 1))


def normalize_acronym_claim(text):
    """Canonicalize complete acronym relations without looking at the answer key.

    This grammar is generator-independent. Unrecognized, qualified, compound or
    incomplete claims stay verbatim rather than losing any assertions.
    """
    value = text.strip().rstrip('.').strip()
    acronym = r'(?P<acronym>[A-Z]{2,8})'
    letter = r'(?:[Tt]he letter |[Tt]he )?[\"\u201c\u2018\x27]?(?P<letter>[A-Z])[\"\u201d\u2019\x27]?'
    relation = (r'(?P<relation>stands for|means|represents|denotes|refers to|'
                r'does not stand for|does not mean|does not represent|'
                r'doesn\x27t stand for|doesn\x27t mean|doesn\x27t represent)')
    meaning = r'(?P<meaning>[A-Za-z][A-Za-z -]{0,100})'
    patterns = [
        r'In (?:a |an |the )?' + acronym + r'(?: interface| acronym)?,\s*' + letter + r'\s+' + relation + r'\s+' + meaning,
        letter + r' (?:in|of) (?:the acronym |the )?' + acronym + r'(?: interface)?\s+' + relation + r'\s+' + meaning,
        acronym + r'[\x27\u2019]s ' + letter + r'\s+' + relation + r'\s+' + meaning,
        letter + r'\s+' + relation + r'\s+' + meaning + r' in (?:a |an |the )?' + acronym + r'(?: interface| acronym)?',
    ]
    for pattern in patterns:
        match = re.fullmatch(pattern, value)
        if not match:
            continue
        target = match['meaning'].strip()
        if re.search(r'\b(?:and|or|not|no|never|only|always|sometimes|usually|may|might|must|can|could|is|are|was|were|in|of)\b', target, re.I):
            return text
        negative = match['relation'].startswith(('does not', "doesn't"))
        verb = 'does not represent' if negative else 'represents'
        return f"The letter {match['letter']} in the acronym {match['acronym']} {verb} {target}."
    return text


def retrieve(chunks, claim, question='', limit=3, index_text=None):
    """Lexical relevance ranks candidates; only the classifier assesses support."""
    claim = normalize_acronym_claim(claim)
    # A whole expansion or a different letter's definition is ambiguous evidence
    # for a letter-specific claim. When the source has an explicit mapping, keep
    # that subject as the retrieval anchor, including for incorrect/negated claims.
    letter_subject = re.match(r'^(?:The )?(?:letter )?([A-Z]) in (?:the acronym )?([A-Z]{2,8})\b', claim.strip())
    if letter_subject:
        focused = [c for c in chunks if c.get('passage_kind') == 'acronym_letter'
                   and c.get('letter') == letter_subject[1] and c.get('acronym') == letter_subject[2]]
        if focused:
            chunks = focused
    # Structured source passages have explicit subjects/relations absent from
    # the raw bullets. Rank their actual classifier input, retaining raw excerpts.
    def index_words(text):
        return topic_words(index_text(text) if index_text is not None else text)
    bags = [Counter(index_words(c.get('model_text', c['excerpt']))) for c in chunks]
    query = Counter(index_words(claim))
    topic = coverage_topic(claim)
    anchors = set(topic) - {'interface', 'prototype', 'system', 'topic', 'type', 'user'}
    query.update({term: 3 for term in topic})
    for term in set(index_words(question)):
        query[term] += .25
    average = sum(sum(b.values()) for b in bags) / max(len(bags), 1) or 1
    frequencies = Counter(term for bag in bags for term in bag)
    ranked = []
    for chunk, bag in zip(chunks, bags):
        if any(not re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', claim, re.I)
               for name in chunk.get('required_functions', [])):
            continue
        if chunk.get('required_functions'):
            function = r'[A-Za-z_][A-Za-z0-9_]*\(\)'
            edge = re.search(r'(?<!\w)(' + function + r')(?:(?!' + function + r').){0,180}?'
                             r'\b(?:calls?|invokes?)\s+(' + function + r')', claim, re.I)
            if edge and [edge[1].lower(), edge[2].lower()] != chunk.get('source_call_edge'):
                continue  # This bundle does not document the asserted directed call.
        # A generic interface page cannot crowd out a page naming the requested topic.
        if anchors and not anchors.issubset(bag):
            continue
        score = 0
        for term, weight in query.items():
            count = bag[term]
            if count:
                inverse = math.log(1 + (len(bags) - frequencies[term] + .5) / (frequencies[term] + .5))
                score += weight * inverse * count * 2.2 / (count + 1.2 * (.25 + .75 * sum(bag.values()) / average))
        if score > 0:
            ranked.append({**chunk, 'retrieval_score': round(score, 4),
                           'direct_topic_match': direct_topic_match(claim, chunk['excerpt'])})
    claim_terms = set(index_words(claim))
    ranked = sorted(ranked, key=lambda c: (c['direct_topic_match'],
                    len(claim_terms.intersection(index_words(c.get('model_text', c['excerpt'])))),
                    c['retrieval_score']), reverse=True)
    selected = ranked[:limit]
    # Keep one complete sentence window when lexical windows with clipped
    # boundaries otherwise consume the shortlist. Pronouns and category lists
    # often need several neighbouring sentences to establish their subject.
    # Match the shortlist's lexical coverage; never use verifier scores here.
    if selected:
        best_coverage = max(len(claim_terms.intersection(index_words(c.get('model_text', c['excerpt']))))
                            for c in selected)
        complete = [c for c in ranked if c.get('passage_kind') == 'sentence_window'
                    and len(claim_terms.intersection(index_words(c.get('model_text', c['excerpt'])))) >= best_coverage]
        if complete and not any(c.get('passage_kind') == 'sentence_window' for c in selected):
            selected[-1] = min(complete, key=lambda c: len(c.get('model_text', c['excerpt']).split()))
    # Reserve a literal overview passage for lecture-coverage claims, rather
    # than spending all slots on repeated excerpts from detailed topic slides.
    if topic and re.search(r'\b(?:listed|covered|discussed)\s+in\b', claim, re.I):
        overview = next((c for c in ranked if c['direct_topic_match'] and
                         re.search(r'\b(?:we will learn|topics covered|course outline|learning objectives)\b',
                                   normalize_slide_text(c['excerpt']), re.I)), None)
        if overview is not None and overview not in selected and selected:
            selected[-1] = overview
    return selected


def split_statements(answer):
    statements = [re.sub(r'^\s*(?:[-*\u2022\u2013\u2014](?=[A-Za-z\s])\s*|\d+[.)]\s+)', '', s).strip()
                  for line in re.split(r'\n+', answer.strip())
                  for a, b in sentence_spans(line) for s in [line[a:b]] if s.strip()]
    if not statements or len(statements) > 12:
        raise ValueError('Paste 1–12 sentences or bullet points at a time.')
    return statements


def expand_list_claims(answer):
    """Inherit lecture-coverage wording for noun-only bullets after an explicit intro."""
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    prepared = []; skipped = []; coverage = False; consumed = set()
    bullet = re.compile(r'^(?:[-*•\u2013\u2014]|\d+[.)])\s+')
    for index, line in enumerate(lines):
        if index in consumed:
            continue
        # Skip only a narrow presentation preamble when a real list follows it.
        intro = re.fullmatch(r'(?:Based on (?:the )?lecture slides,\s*)?(?:the )?(?:types of interfaces|interface types|topics)(?: covered)? (?:are|include):', line, re.I)
        if intro and index + 1 < len(lines) and bullet.match(lines[index + 1]):
            coverage = True; skipped.append(line); continue
        item = bullet.sub('', line).strip()
        if coverage and bullet.match(line):
            wrapped = False
            # Continue a wrapped list item ending in "and".
            if item.endswith(' and') and index + 1 < len(lines) and not bullet.match(lines[index + 1]):
                item = item[:-4] + ' and ' + lines[index + 1]
                wrapped = True
            parts = re.split(r'\s+and\s+', item.rstrip('.'))
            noun_only = all(re.fullmatch(r'(?:[A-Z][A-Za-z0-9-]*|\([A-Z]+\))(?:\s+(?:[A-Z][A-Za-z0-9-]*|\([A-Z]+\))){0,7}', part)
                            and not re.search(r'\b(?:is|are|was|were|not|no|never|does|do|can|cannot|must|will|provides|allows|supports)\b', part, re.I) for part in parts)
            if noun_only:
                if wrapped:
                    consumed.add(index + 1)
                for part in parts:
                    # Remove only an acronym that exactly matches the title's initials.
                    match = re.fullmatch(r'(.+?)\s*\(([A-Z]{2,8})\)', part)
                    if match and ''.join(w[0].upper() for w in re.findall(r'[A-Za-z]+', match[1])) == match[2]:
                        part = match[1]
                    prepared.append({'statement': 'The lecture covers ' + part + '.',
                                     'model_statement': 'We will learn ' + part + '.',
                                     'original_item': item})
                continue
        # Do not silently omit substantive sentences or unfamiliar list formats.
        for statement in split_statements(line):
            prepared.append({'statement': statement, 'model_statement': statement})
    if not prepared or len(prepared) > 12:
        raise ValueError('Use 1–12 factual sentences or list items at a time.')
    return prepared, skipped


def split_category_claim(claim):
    """Split nonexclusive category enumerations, retaining a shared subject."""
    text = re.sub(r'^Based on (?:the )?lecture slides,\s*', '', claim['statement'], flags=re.I).rstrip('.')
    # Counts/exclusivity require a whole-sentence proof, not independent membership.
    if re.search(r'\b(?:only|exactly|neither|not|never|no|either)\b|\d', text, re.I):
        return [claim]
    match = re.fullmatch(r'(?:the )?([A-Za-z -]+?) can be (?:categorized|classified|divided) into (.+)', text, re.I)
    if not match:
        match = re.fullmatch(r'(?:the )?types of ([A-Za-z -]+?) (?:include|are) (.+)', text, re.I)
    if not match or not re.search(r'\band\b', match[2], re.I):
        return [claim]
    subject = match[1].strip().lower()
    # Conservative shared-head propagation: list item names must be short noun labels.
    parts = re.split(r',\s*(?:and\s+)?|\s+and\s+', match[2], flags=re.I)
    parts = [p.strip() for p in parts if p.strip()]
    if not 2 <= len(parts) <= 6:
        return [claim]
    singular = subject[:-1] if subject.endswith('s') and not subject.endswith('ss') else subject
    results = []
    for item in parts:
        item = re.sub(r'\s*\((?:[A-Z]{2,8}|(?i:hi|lo)-fi)\)', '', item).strip()
        label = re.sub(r'\s+' + re.escape(subject) + r'$', '', item, flags=re.I).strip()
        if not re.fullmatch(r'[A-Za-z-]+(?:\s+[A-Za-z-]+){0,4}', label):
            return [claim]
        if re.search(r'\b(?:is|are|was|were|can|cannot|must|will|has|have|provides|allows|supports|not|no)\b', label, re.I):
            return [claim]
        statement = f'{label[:1].upper() + label[1:]} {subject} are a type of {singular}.'
        results.append({'statement': statement, 'model_statement': statement,
                        'original_statement': claim['statement'], 'claim_kind': 'category_membership',
                        'category_terms': tokens(label)})
    return results


def check_pdf_answer(data, answer, question, verify, request_class, validate_pair, pages=None, structured_claims=None):
    pages = extract_pages(data) if pages is None else pages
    chunks = chunks_for_pages(pages)
    checks = []
    if structured_claims is None:
        prepared, skipped = expand_list_claims(answer)
    else:
        if not structured_claims or len(structured_claims) > 12 or any(not isinstance(c, str) or not c.strip() for c in structured_claims):
            raise ValueError('Need 1–12 nonempty structured claims.')
        prepared = [{'statement': c, 'model_statement': c} for c in structured_claims]
        skipped = []
    prepared = [part for claim in prepared for part in split_category_claim(claim)]
    aliases = document_acronyms(pages)
    names = source_name_aliases('\n'.join(p['text'] for p in pages))
    for claim in prepared:
        claim['unresolved_names'] = unresolved_source_names(claim['model_statement'], names)
        model_statement = normalize_verified_acronyms(claim['model_statement'], aliases)
        canonical = normalize_acronym_claim(model_statement)
        canonical, name_changes = normalize_source_names(canonical, names)
        transformations = []
        if model_statement != claim['model_statement']:
            transformations.append('source-confirmed acronym expansion retained; parenthetical acronym omitted')
        if canonical != model_statement:
            transformations.append('Source-grounded model-input normalization; original statement retained.')
        if name_changes:
            claim['name_normalization'] = name_changes
        if transformations:
            claim['model_statement'] = canonical
            claim['claim_normalization'] = ' '.join(transformations)
    if len(prepared) > 12:
        raise ValueError('This answer expands to more than 12 claims. Ask a narrower question.')
    for claim in prepared:
        statement = claim['statement']
        if claim.get('unresolved_names'):
            checks.append({**claim, 'verdict': 'UNVERIFIED', 'evidence': [],
                           'identity_note': 'The source does not establish the full name used in this claim; the shorter name was not treated as an alias.',
                           'retrieved_passages': 0, 'checked_passages': 0, 'stopped_after_support': False})
            continue
        validate_pair('Evidence.', claim['model_statement'])
        evidence = []
        candidates = retrieve(chunks, statement, question)
        # When an eligible joint proof covers additional claim terms, do not
        # let a contained, incomplete single page overrule it. This is chosen
        # before classification, not as a response to a BLOCK score.
        query_terms = set(topic_words(claim['model_statement']))
        joint = [(set(c['pages']), query_terms.intersection(topic_words(c['excerpt'])))
                 for c in candidates if c.get('source_passages')]
        candidates = [c for c in candidates if c.get('source_passages') or not any(
            c['page'] in ids and query_terms.intersection(topic_words(c['excerpt'])) < covered
            for ids, covered in joint)]
        for candidate in candidates:
            if claim.get('category_terms') and not set(claim['category_terms']).issubset(tokens(candidate['excerpt'])):
                continue
            excerpt = candidate['excerpt']
            too_large = False
            while True:
                model_context = normalize_slide_text(candidate.get('model_text', excerpt))
                relevant_names = {c['full_name']: c['short_name'] for c in claim.get('name_normalization', [])}
                model_context, context_names = normalize_source_names(model_context, relevant_names)
                model_statement = normalize_slide_text(claim['model_statement'])
                try:
                    validate_pair(model_context, model_statement)
                    break
                except Exception as error:
                    if getattr(error, 'status_code', None) != 400:
                        raise
                    if candidate.get('source_passages'):
                        # Never silently discard one page or truncate a joint
                        # proof. Single-page candidates remain available.
                        too_large = True
                        break
                    if candidate.get('model_text'):
                        raise ValueError('A structured passage exceeds the token limit; use a shorter source.') from error
                    if len(excerpt) < 100:
                        raise ValueError('A statement is too long. Split it into shorter sentences.') from error
                    excerpt = excerpt[:len(excerpt) // 2].rsplit(' ', 1)[0]
            if too_large:
                continue
            result = verify(request_class(context=model_context, response=model_statement)).model_dump()
            evidence.append({**candidate, 'excerpt': excerpt, 'model_context': model_context,
                             'name_normalization': context_names + claim.get('name_normalization', []),
                             'text_normalized': model_context != excerpt, **result})
            # The decision is existential: later candidates cannot undo a PASS.
            # Retrieval already puts direct topic matches first. Keep untested
            # passages out of the evidence list rather than label them unsupported.
            if result['verdict'] == 'PASS':
                break
        evidence.sort(key=lambda e: (e['verdict'] == 'PASS', e.get('direct_topic_match', False),
                                     e.get('retrieval_score', 0), e['pass_probability']), reverse=True)
        checks.append({**claim, 'statement': statement,
                       'verdict': 'PASS' if any(e['verdict'] == 'PASS' for e in evidence) else 'BLOCK',
                       'retrieved_passages': len(candidates), 'checked_passages': len(evidence),
                       'stopped_after_support': bool(any(e['verdict']=='PASS' for e in evidence) and len(evidence)<len(candidates)),
                       'evidence': evidence})
    overall = ('BLOCK' if any(c['verdict'] == 'BLOCK' for c in checks) else
               'UNVERIFIED' if any(c['verdict'] == 'UNVERIFIED' for c in checks) else 'PASS')
    return {'verdict': overall,
            'checks': checks, 'page_count': len(pages), 'unreadable_pages': [p['page'] for p in pages if not p['text']],
            'checked_statements': len(checks), 'answer': answer,
            'skipped_preambles': skipped,
            'warning': f'Searched extracted text on {sum(bool(p["text"]) for p in pages)} of {len(pages)} PDF pages. Only retrieved passages were classified. Missing support is not proof of falsehood. PDF page numbers may differ from printed slide numbers. Diagrams are not read.'}
