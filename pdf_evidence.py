"""Page-preserving extraction and passage retrieval for local PDF checks."""
import io
import math
import re
import unicodedata
from collections import Counter
from pypdf import PdfReader

MAX_BYTES = 12 * 1024 * 1024
STOP = set('a an the is are was were be been of to in on at for and or with this that it its as by from does do what which how explain'.split())


def normalize_slide_text(text):
    """Remove extraction artifacts without paraphrasing or changing numbers/negation."""
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[\uE000-\uF8FF\u2022\u25a0\u25a1\u25cf\ufffd]', ' ', text)
    text = text.replace('\u00ad', '')
    return ' '.join(text.split())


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


def chunks_for_pages(pages):
    chunks = []
    for page in pages:
        words = list(re.finditer(r'\S+', page['text']))
        for start in range(0, len(words), 70):
            stop = min(start + 90, len(words))
            chunks.append({'page': page['page'], 'excerpt': page['text'][words[start].start():words[stop - 1].end()]})
            if stop == len(words):
                break
        # Keep literal sentence spans as additional candidates. Long narrative
        # chunks can obscure a short fact; retain wider chunks for context too.
        starts = [0] + [m.end() for m in re.finditer(r'(?<=[.!?])\s+(?=[A-Z])', page['text'])]
        ends = starts[1:] + [len(page['text'])]
        for start, end in zip(starts, ends):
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
    return chunks


def tokens(text):
    return [w for w in re.findall(r'[^\W_]+', text.lower()) if w not in STOP]


def topic_words(text):
    text = re.sub(r'\bmulti[ -]modal\b', 'multimodal', text, flags=re.I)
    return [w[:-1] if w in ('interfaces', 'prototypes', 'systems') else w for w in tokens(text)]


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


def retrieve(chunks, claim, question='', limit=3):
    """Lexical relevance ranks candidates; only the classifier assesses support."""
    bags = [Counter(topic_words(c['excerpt'])) for c in chunks]
    query = Counter(topic_words(claim))
    topic = coverage_topic(claim)
    anchors = set(topic) - {'interface', 'prototype', 'system', 'topic', 'type', 'user'}
    query.update({term: 3 for term in topic})
    for term in set(topic_words(question)):
        query[term] += .25
    average = sum(sum(b.values()) for b in bags) / max(len(bags), 1) or 1
    frequencies = Counter(term for bag in bags for term in bag)
    ranked = []
    for chunk, bag in zip(chunks, bags):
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
    ranked = sorted(ranked, key=lambda c: (c['direct_topic_match'], c['retrieval_score']), reverse=True)
    selected = ranked[:limit]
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
                  for s in re.split(r'\n+|(?<=[.!?])\s+(?=[A-Z])', answer.strip()) if s.strip()]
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
    for claim in prepared:
        model_statement = normalize_verified_acronyms(claim['model_statement'], aliases)
        if model_statement != claim['model_statement']:
            claim['model_statement'] = model_statement
            claim['claim_normalization'] = 'source-confirmed acronym expansion retained; parenthetical acronym omitted'
    if len(prepared) > 12:
        raise ValueError('This answer expands to more than 12 claims. Ask a narrower question.')
    for claim in prepared:
        statement = claim['statement']
        validate_pair('Evidence.', claim['model_statement'])
        evidence = []
        candidates = retrieve(chunks, statement, question)
        for candidate in candidates:
            if claim.get('category_terms') and not set(claim['category_terms']).issubset(tokens(candidate['excerpt'])):
                continue
            excerpt = candidate['excerpt']
            while True:
                model_context = normalize_slide_text(excerpt)
                model_statement = normalize_slide_text(claim['model_statement'])
                try:
                    validate_pair(model_context, model_statement)
                    break
                except Exception as error:
                    if getattr(error, 'status_code', None) != 400:
                        raise
                    if len(excerpt) < 100:
                        raise ValueError('A statement is too long. Split it into shorter sentences.') from error
                    excerpt = excerpt[:len(excerpt) // 2].rsplit(' ', 1)[0]
            result = verify(request_class(context=model_context, response=model_statement)).model_dump()
            evidence.append({**candidate, 'excerpt': excerpt, 'model_context': model_context,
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
    return {'verdict': 'PASS' if all(c['verdict'] == 'PASS' for c in checks) else 'BLOCK',
            'checks': checks, 'page_count': len(pages), 'unreadable_pages': [p['page'] for p in pages if not p['text']],
            'checked_statements': len(checks), 'answer': answer,
            'skipped_preambles': skipped,
            'warning': f'Searched extracted text on {sum(bool(p["text"]) for p in pages)} of {len(pages)} PDF pages. Only retrieved passages were classified. Missing support is not proof of falsehood. PDF page numbers may differ from printed slide numbers. Diagrams are not read.'}
