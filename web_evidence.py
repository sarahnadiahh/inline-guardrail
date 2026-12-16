"""Fetch cited public web pages, then independently check retrieved passages."""
import ipaddress
import socket
import time
import re
from html.parser import HTMLParser
from urllib.parse import urlsplit, urljoin

import requests
from pdf_evidence import chunks_for_pages, retrieve, normalize_slide_text, normalize_acronym_claim, topic_words


def public_url(url):
    parts = urlsplit(url)
    if parts.scheme not in ('http', 'https') or not parts.hostname or parts.username or parts.password:
        raise ValueError('Only public HTTP(S) source URLs are supported.')
    if parts.port not in (None, 80, 443):
        raise ValueError('Unsupported source port.')
    addresses = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == 'https' else 80), type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(address[4][0]).is_global for address in addresses):
        raise ValueError('Private network sources are not fetched.')
    return url


class TextExtractor(HTMLParser):
    """Keep main article structure and inline text without executing page content."""
    VOID = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'}
    SKIP = {'head', 'script', 'style', 'noscript', 'svg', 'nav', 'footer', 'aside', 'form', 'template', 'canvas', 'button', 'select', 'datalist', 'dialog'}
    BLOCK = {'p', 'div', 'section', 'article', 'main', 'header', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
             'li', 'ul', 'ol', 'blockquote', 'pre', 'tr', 'dl', 'dt', 'dd'}
    BODY_CLASSES = {'entry-content', 'article-body', 'article-content', 'post-content', 'post-body', 'entry-body'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = {'tag': 'document', 'attrs': {}, 'children': []}
        self.stack = [self.root]
        self.nodes = 0

    def handle_starttag(self, tag, attrs):
        self.nodes += 1
        if self.nodes > 30_000 or len(self.stack) > 256:
            raise ValueError('Source HTML is too complex.')
        if tag in ('br', 'hr'):
            self.stack[-1]['children'].append('\n')
            return
        # Common optional end tags: do not nest all paragraphs/list items.
        if tag in ('p', 'li') and self.stack[-1]['tag'] == tag:
            self.stack.pop()
        node = {'tag': tag, 'attrs': dict(attrs), 'children': []}
        self.stack[-1]['children'].append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index]['tag'] == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        self.stack[-1]['children'].append(data)

    def _hidden(self, node):
        attrs = node['attrs']
        return (node['tag'] in self.SKIP or 'hidden' in attrs or 'inert' in attrs
                or (attrs.get('aria-hidden') or '').lower() == 'true'
                or (attrs.get('role') or '').lower() in ('navigation', 'complementary', 'dialog', 'menu', 'menubar', 'listbox')
                or bool(re.search(r'(?:display\s*:\s*none|visibility\s*:\s*hidden)', attrs.get('style') or '', re.I)))

    def _render(self, node, content=False):
        if isinstance(node, str):
            return '\n' if node == '\n' else re.sub(r'\s+', ' ', node)
        if self._hidden(node):
            return ''
        content = content or node['tag'] in ('main', 'article') or node['attrs'].get('role') == 'main'
        if node['tag'] == 'header' and not content:
            return ''
        value = ''.join(self._render(child, content) for child in node['children'])
        if node['tag'] in ('td', 'th'):
            return ' ' + ' '.join(value.split()) + ' '
        # Directory/profile cards often use CSS block fields on <span> elements.
        # Keep name/designation boundaries without guessing a factual sentence.
        semantic_field = (node['attrs'].get('itemprop') in ('name', 'jobTitle') or
                          any(re.search(r'(?:^|[-_])(?:name|designation|position|role|job-title)$', name)
                              for name in (node['attrs'].get('class') or '').split()))
        if node['tag'] == 'span' and semantic_field:
            return '\n' + value + '\n'
        return '\n' + value + '\n' if node['tag'] in self.BLOCK else value

    def _content_root(self):
        groups = [[], [], []]
        def collect(node):
            if isinstance(node, str) or self._hidden(node):
                return
            if node['tag'] == 'main' or node['attrs'].get('role') == 'main':
                groups[0].append(node)
            elif node['tag'] == 'article':
                groups[1].append(node)
            elif self.BODY_CLASSES.intersection((node['attrs'].get('class') or '').split()):
                groups[2].append(node)
            for child in node['children']:
                collect(child)
        collect(self.root)
        for candidates in groups:
            meaningful = [node for node in candidates if self._render(node, True).strip()]
            if meaningful:
                return max(meaningful, key=lambda node: len(self._render(node, True)))
        return self.root

    @property
    def parts(self):
        selected = self._content_root()
        text = self._render(selected, selected is not self.root)
        return [' '.join(line.split()) for line in text.splitlines() if line.strip()]

    @property
    def table_passages(self):
        """Keep literal table headings, column headers and each row together."""
        passages = []
        headings = {}
        def descendants(node, tag, stop_at_cells=False):
            for child in node['children']:
                if isinstance(child, str) or self._hidden(child):
                    continue
                if child['tag'] == tag:
                    yield child
                elif child['tag'] != 'table' and not (stop_at_cells and child['tag'] in ('td', 'th')):
                    yield from descendants(child, tag, stop_at_cells)
        def cells(row):
            found = []
            def visit(node):
                for child in node['children']:
                    if isinstance(child, str) or self._hidden(child):
                        continue
                    if child['tag'] in ('th', 'td'):
                        found.append(child)
                    elif child['tag'] != 'table':
                        visit(child)
            visit(row)
            return found
        def visit(node):
            if isinstance(node, str) or self._hidden(node) or len(passages) >= 200:
                return
            if node['tag'] in ('h1', 'h2', 'h3'):
                level = int(node['tag'][1])
                for old in list(headings):
                    if old >= level:
                        del headings[old]
                headings[level] = ' '.join(self._render(node, True).split())
            if node['tag'] == 'table':
                context = [headings[k] for k in sorted(headings)]
                context += [' '.join(self._render(c, True).split()) for c in descendants(node, 'caption')]
                headers = []
                for row in descendants(node, 'tr'):
                    row_cells = cells(row)
                    if not row_cells:
                        continue
                    value = ' | '.join(' '.join(self._render(c, True).split()) for c in row_cells)
                    if all(c['tag'] == 'th' for c in row_cells):
                        if len(headers) < 2:
                            headers.append(value)
                        continue
                    spans = list(dict.fromkeys(s for s in context + headers + [value] if s.strip()))
                    excerpt = '\n'.join(spans)
                    if 3 <= len(excerpt.split()) <= 160:
                        passages.append({'excerpt': excerpt, 'source_spans': spans, 'passage_kind': 'web_table_row',
                                         'transformation': 'Literal source headings and column headers kept with a single table row.'})
                    if len(passages) >= 200:
                        break
            for child in node['children']:
                visit(child)
        visit(self._content_root())
        return passages

    @property
    def list_passages(self):
        """Keep a leaf list item with its literal article/section headings."""
        passages, headings = [], {}
        def visit(node):
            if isinstance(node, str) or self._hidden(node) or len(passages) >= 200:
                return
            if node['tag'] in ('h1', 'h2', 'h3', 'h4'):
                level = int(node['tag'][1])
                for old in list(headings):
                    if old >= level:
                        del headings[old]
                headings[level] = ' '.join(self._render(node, True).split())
            if node['tag'] == 'li' and not any(
                    isinstance(c, dict) and c['tag'] in ('ul', 'ol') for c in node['children']):
                value = ' '.join(self._render(node, True).split())
                spans = [headings[k] for k in sorted(headings)] + [value]
                if headings and value and 3 <= len(' '.join(spans).split()) <= 160:
                    passages.append({'excerpt': '\n'.join(spans), 'source_spans': spans,
                        'passage_kind': 'web_list_item',
                        'transformation': 'Literal article and section headings retained with one list item.'})
            for child in node['children']:
                visit(child)
        visit(self._content_root())
        return passages

    @property
    def person_passages(self):
        """Keep visible schema.org Person name/jobTitle fields in the same scope."""
        passages = []
        def is_person(node):
            return 'itemscope' in node['attrs'] and any(
                value.rstrip('/').rsplit('/', 1)[-1] == 'Person'
                for value in (node['attrs'].get('itemtype') or '').split())
        def visit(node):
            if isinstance(node, str) or self._hidden(node) or len(passages) >= 100:
                return
            if is_person(node):
                names, roles = [], []
                def fields(current):
                    for child in current['children']:
                        if isinstance(child, str) or self._hidden(child):
                            continue
                        if 'itemscope' in child['attrs']:
                            continue
                        props = (child['attrs'].get('itemprop') or '').split()
                        value = ' '.join(self._render(child, True).split())
                        if value and 'name' in props:
                            names.append(value)
                        if value and 'jobTitle' in props:
                            roles.append(value)
                        fields(child)
                fields(node)
                names = list(dict.fromkeys(names))
                if len(names) == 1:
                    for role in list(dict.fromkeys(roles))[:4]:
                        spans = [names[0], role]
                        excerpt = '\n'.join(spans)
                        if len(excerpt.split()) <= 80:
                            passages.append({'excerpt': excerpt, 'source_spans': spans,
                                'passage_kind': 'web_person_record',
                                'transformation': 'Visible name and jobTitle fields belonging to one Person record.'})
            for child in node['children']:
                visit(child)
        visit(self._content_root())
        return passages

    @property
    def labelled_passages(self):
        """Retain local name/alias/role fields in one literal paragraph scope."""
        passages = []
        document_heading = []
        pattern = re.compile(r"^([A-Za-z][A-Za-z0-9 ()/_'-]{0,45}):\s*(\S.*)$")
        def visit(node):
            if isinstance(node, str) or self._hidden(node) or len(passages) >= 200:
                return
            if node['tag'] == 'h1' and not document_heading:
                document_heading.append(' '.join(self._render(node, True).split()))
            if node['tag'] == 'p':
                lines = [' '.join(line.split()) for line in self._render(node, True).splitlines() if line.strip()]
                fields = [(i, pattern.fullmatch(line)) for i, line in enumerate(lines) if pattern.fullmatch(line)]
                keys = [m[1].lower() for _, m in fields]
                # Repeated labels can indicate several people in one paragraph;
                # do not assign one person's role to another person's name.
                if 2 <= len(fields) <= 40 and len(set(keys)) == len(keys):
                    context = document_heading + lines[:fields[0][0]][:6]
                    identity = [lines[i] for i, _ in fields[:2]]
                    for index, _ in fields:
                        spans = list(dict.fromkeys(s for s in context + identity + [lines[index]] if s))
                        excerpt = '\n'.join(spans)
                        if len(excerpt.split()) <= 160:
                            passages.append({'excerpt': excerpt, 'source_spans': spans,
                                'passage_kind': 'web_labelled_record',
                                'transformation': 'Literal headings and labelled fields from one paragraph kept together.'})
                        if len(passages) >= 200:
                            break
            for child in node['children']:
                visit(child)
        visit(self._content_root())
        return passages


def decode_source(data, content_type, fallback=None):
    """Honor declared encodings; do not assume requests' HTML Latin-1 default."""
    declared = re.search(r'charset\s*=\s*[\"\x27]?([A-Za-z0-9._-]+)', content_type, re.I)
    meta = re.search(rb'<meta\b[^>]*charset\s*=\s*[\"\x27]?([A-Za-z0-9._-]+)', data[:8192], re.I)
    encodings = [declared[1] if declared else None, meta[1].decode('ascii') if meta else None,
                 'utf-8-sig', fallback, 'windows-1252']
    for encoding in encodings:
        if not encoding:
            continue
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            pass
    return data.decode('utf-8', errors='replace')


def web_passages(text):
    """Preserve paragraph boundaries, plus short adjacent spans for pronouns."""
    chunks = [{k:v for k,v in c.items() if k != 'page'}
              for c in chunks_for_pages([{'page': 1, 'text': text}])]
    lines = [m for m in re.finditer(r'[^\r\n]+', text) if m.group().strip()]
    seen = {c['excerpt'] for c in chunks}
    for index, line in enumerate(lines):
        for width in (1, 2):
            if index + width > len(lines):
                continue
            excerpt = text[line.start():lines[index + width - 1].end()].strip()
            if 3 <= len(excerpt.split()) <= 160 and excerpt not in seen:
                chunks.append({'excerpt': excerpt, 'passage_kind': 'web_paragraph'})
                seen.add(excerpt)
    return chunks


def normalize_number_terms(text):
    """Index ordinal spellings equivalently; never change classifier evidence."""
    names = 'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth'.split()
    ordinals = {name: index for index, name in enumerate(names, 1)}
    ordinals.update(dict(zip('twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth'.split(), range(20, 100, 10))))
    tens = dict(zip('twenty thirty forty fifty sixty seventy eighty ninety'.split(), range(20, 100, 10)))
    compound = r'\b(' + '|'.join(tens) + r')[ -]+(' + '|'.join(names[:9]) + r')\b'
    text = re.sub(compound, lambda m: str(tens[m[1].lower()] + ordinals[m[2].lower()]), text, flags=re.I)
    pattern = r'\b(?:\d+(?:st|nd|rd|th)|' + '|'.join(ordinals) + r')\b'
    return re.sub(pattern, lambda m: str(ordinals[m[0].lower()]) if m[0].lower() in ordinals
                  else re.sub(r'(?:st|nd|rd|th)$', '', m[0], flags=re.I), text, flags=re.I)


def prepare_web_claims(answer, chunks):
    """Protect source-listed titles and distribute only explicit dated lists."""
    protected = set()
    for match in re.finditer(r'\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr)\.', answer):
        protected.add(match.end() - 1)
    # A title before a year is taken from fetched source text, never invented
    # from the question. Only punctuation inside that exact title is protected.
    titles = set()
    for chunk in chunks:
        for match in re.finditer(r'(?m)^\s*(?:[-*\u2022]\s*)?([^\n]{2,180}?)\s*\((?:19|20)\d{2}(?:[,)]|[\u2013-])', chunk['excerpt']):
            title = match[1].strip()
            if len(title.split()) <= 24:
                titles.add(title)
    for title in titles:
        for match in re.finditer(re.escape(title), answer):
            protected.update(match.start() + i for i, c in enumerate(title) if c in '.!?')
    sentences, start = [], 0
    for boundary in re.finditer(r'\n+|(?<=[.!?])\s+(?=[A-Z])', answer):
        if '\n' not in boundary[0] and boundary.start() - 1 in protected:
            continue
        sentences.append(answer[start:boundary.start()])
        start = boundary.end()
    sentences.append(answer[start:])
    prepared = []
    for sentence in sentences:
        sentence = re.sub(r'^\s*(?:[-*\u2022\u2013\u2014]\s*|\d+[.)]\s+)', '', sentence).strip()
        if not sentence:
            continue
        # Require a complete positive appearance predicate and an exhaustive
        # sequence of title (year) items. Do not distribute negation, counts,
        # exclusivity or ambiguous conjunctions into independent assertions.
        match = re.fullmatch(r'(.+?\b(?:appeared|starred)\s+in\s+(?:(?:guest or supporting|guest|supporting|main)\s+(?:television\s+)?roles\s+in\s+)?)(.+)', sentence.rstrip('.'))
        items = []
        if (match and not re.search(r'\b(?:not|never|only|exactly|neither|either|no)\b|\d', match[1], re.I)
                and not re.match(r'(?:not|only|exactly|neither|either|no)\b', match[2], re.I)):
            tail = match[2]
            item_pattern = r'([^()\n]+?\((?:19|20)\d{2}\))'
            while tail:
                item = re.match(item_pattern, tail)
                if not item:
                    items = []; break
                items.append(item[1].strip())
                tail = tail[item.end():]
                if tail:
                    separator = re.match(r'(?:,\s*(?:and\s+)?|\s+and\s+)', tail)
                    if not separator:
                        items = []; break
                    tail = tail[separator.end():]
                    if not tail:
                        items = []; break
        if len(items) >= 2:
            prepared.extend({'statement': match[1] + item + '.', 'original_statement': sentence,
                             'claim_normalization': 'Shared appearance predicate retained for each dated title.'}
                            for item in items)
        else:
            prepared.append({'statement': sentence})
    if not prepared or len(prepared) > 24:
        raise ValueError('Need 1–24 web claims after list expansion.')
    return prepared


def _rank_web_passages(chunks, statement, question, limit=3):
    """Rank full-claim coverage before captions that only name the subject."""
    normalized = normalize_number_terms(statement)
    numbers = set(re.findall(r'\b\d+(?:\.\d+)?\b', normalized))
    # PDF retrieval prioritizes heading/topic matches. On the web, repeated
    # captions can consume that shortlist before the actual relation is seen.
    # Score all available chunks before applying the web evidence budget.
    candidates = retrieve(chunks, statement, question, limit=len(chunks),
                          index_text=normalize_number_terms)
    terms = set(topic_words(normalized)) - GAP_STOP
    def coverage(candidate):
        value = normalize_number_terms(candidate.get('model_text', candidate['excerpt']))
        return len(terms.intersection(topic_words(value)))
    work = re.fullmatch(r'.+?\b(?:appeared|starred)\s+in\s+(?:(?:guest or supporting|guest|supporting|main)\s+(?:television\s+)?roles\s+in\s+)?(.+?)\s*\((?:19|20)\d{2}\)\.?', statement)
    if work:
        # Match the complete title before a source year, so a special/behind-
        # the-scenes production cannot displace the series with the same name.
        # The year itself is deliberately NOT matched: wrong-year claims must
        # still retrieve the real entry so NLI can reject the mismatch.
        title = re.compile(r'(?<!\w)' + re.escape(work[1].strip()) + r'\s*\((?:19|20)\d{2}', re.I)
        scoped = [c for c in candidates if c.get('passage_kind') == 'web_list_item'
                  and title.search(c.get('source_spans', [''])[-1])]
        if scoped:
            # Avoid borrowing a neighbouring production's role or year from
            # a broad paragraph when an exact, independently scoped row exists.
            candidates = scoped
        candidates.sort(key=lambda c: (bool(title.search(c['excerpt'])),
                        c.get('passage_kind') == 'web_list_item', coverage(c), c['retrieval_score']), reverse=True)
        return candidates[:limit]
    if numbers:
        subject = set(topic_words(normalized)) - numbers
        def detail_score(candidate):
            value = normalize_number_terms(candidate.get('model_text', candidate['excerpt']))
            # A matching number in an unrelated paragraph is insufficient.
            overlap = subject.intersection(topic_words(value))
            return len(numbers.intersection(re.findall(r'\b\d+(?:\.\d+)?\b', value))) if len(overlap) >= min(2, len(subject)) else 0
        def context_score(candidate):
            if candidate.get('passage_kind') == 'web_table_row':
                return 2
            return 1 if len(candidate['excerpt'].split()) >= 8 else 0
        candidates.sort(key=lambda c: (detail_score(c), context_score(c), c['direct_topic_match'], c['retrieval_score']), reverse=True)
    else:
        # Relevance is not support: negated or contradictory passages remain
        # eligible and are judged by the same NLI verifier.
        candidates.sort(key=lambda c: (coverage(c), c['retrieval_score']), reverse=True)
    return candidates[:limit]


def retrieve_web_passages(chunks, statement, question, limit=3):
    """Align claims to cited sources, then let the verifier judge real passages."""
    canonical = normalize_slide_text(normalize_number_terms(statement)).lower().rstrip('.')
    terms = set(topic_words(canonical)) - GAP_STOP
    def alignment(chunk):
        score = 0
        for segment in chunk.get('grounded_segments', []):
            value = normalize_slide_text(normalize_number_terms(segment)).lower().rstrip('.')
            if value == canonical:
                return 2
            if terms and terms.issubset(set(topic_words(value))):
                score = 1
        return score
    best = max((alignment(c) for c in chunks), default=0)
    aligned = [c for c in chunks if best and alignment(c) == best]
    primary = _rank_web_passages(aligned, statement, question, limit) if aligned else []
    general = _rank_web_passages(chunks, statement, question, limit)
    result = []
    seen = set()
    for candidate in primary + general:
        key = (candidate.get('url'), candidate['excerpt'], candidate.get('model_text'))
        if key not in seen:
            result.append(candidate)
            seen.add(key)
    return result


def fetch_source(url):
    with requests.Session() as session:
        session.trust_env = False
        session.headers['User-Agent'] = 'InlineGuardrailDemo/1.0'
        for _ in range(5):
            public_url(url)
            with session.get(url, timeout=(5, 10), stream=True, allow_redirects=False) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    url = urljoin(url, response.headers.get('Location', ''))
                    continue
                response.raise_for_status()
                content_type = response.headers.get('Content-Type', '').lower()
                if not any(kind in content_type for kind in ('text/html', 'text/plain', 'application/xhtml')):
                    raise ValueError('Source is not a readable web page.')
                data = bytearray(); deadline = time.monotonic() + 15
                for block in response.iter_content(16384):
                    data.extend(block)
                    if len(data) > 1_000_000 or time.monotonic() > deadline:
                        raise ValueError('Source is too large or too slow.')
                text = decode_source(bytes(data), content_type, response.encoding)
                table_passages = []
                person_passages = []
                labelled_passages = []
                list_passages = []
                if 'html' in content_type:
                    parser = TextExtractor(); parser.feed(text); text = '\n'.join(parser.parts)
                    table_passages = parser.table_passages
                    person_passages = parser.person_passages
                    labelled_passages = parser.labelled_passages
                    list_passages = parser.list_passages
                if len(text.strip()) < 60:
                    raise ValueError('Not enough readable text on this source.')
                return {'url': url, 'text': text[:100_000], 'table_passages': table_passages,
                        'structured_passages': table_passages + person_passages + labelled_passages + list_passages}
    raise ValueError('Too many source redirects.')


def source_failure_note(error):
    if isinstance(error, requests.exceptions.SSLError):
        return 'The website could not establish a secure HTTPS connection.'
    if isinstance(error, requests.exceptions.Timeout):
        return 'The website timed out.'
    if isinstance(error, requests.exceptions.HTTPError):
        return (f'The website returned HTTP {error.response.status_code}.'
                if error.response is not None else 'The website returned an HTTP error.')
    if isinstance(error, ValueError):
        return str(error)[:200]
    return 'Could not connect to a readable source page.'


GAP_STOP = set(('also currently current former serves served serve serving holds held hold holding '
                'became become been has have had since whose who which when where this these those '
                'their there its his her he she they an any one two stands stand represents represent '
                'means mean includes include consists consist known called named uses use used '
                'can could may might must should would will not no never only always sometimes usually').split())


def missing_evidence_terms(statement, chunks):
    """A lexical discovery hint, not a truth test or classifier override."""
    terms = {w for w in topic_words(statement) if re.fullmatch(r'[a-z]{3,}', w)} - GAP_STOP
    corpus = {w for chunk in chunks for w in topic_words(chunk.get('model_text', chunk['excerpt']))}
    return sorted(terms - corpus)


def select_claim_sources(sources, gaps, limit=4):
    """Use citation associations for discovery only, never as source evidence."""
    unique = []
    seen = set()
    for source in sources:
        if source['url'] not in seen:
            unique.append(source)
            seen.add(source['url'])
    target = {term for gap in gaps for term in gap.get('terms', [])}
    selected = []
    covered = set()
    while unique and len(selected) < limit:
        def score(source):
            label = source.get('title', '') + ' ' + source['url'] + ' ' + ' '.join(source.get('grounded_segments', []))
            return len((target - covered).intersection(topic_words(label)))
        best = max(unique, key=score)
        unique.remove(best)
        selected.append(best)
        label = best.get('title', '') + ' ' + best['url'] + ' ' + ' '.join(best.get('grounded_segments', []))
        covered.update(target.intersection(topic_words(label)))
    return selected


def check_web_answer(generated, question, verify, request_class, validate_pair, source_cache=None, max_sources=4):
    source_cache = {} if source_cache is None else source_cache
    sources = []; chunks = []; seen = set()
    for citation in generated.get('sources', []):
        if citation['url'] in seen:
            continue
        seen.add(citation['url'])
        if len(sources) >= max_sources:
            break
        source = {**citation, 'status': 'unavailable'}
        try:
            if citation['url'] not in source_cache:
                source_cache[citation['url']] = fetch_source(citation['url'])
            fetched = source_cache[citation['url']]
            if isinstance(fetched, Exception):
                raise fetched
            source.update(url=fetched['url'], status='retrieved')
            for chunk in web_passages(fetched['text']) + fetched.get('structured_passages', fetched.get('table_passages', [])):
                chunks.append({**{k:v for k,v in chunk.items() if k != 'page'},
                               'url': fetched['url'], 'title': citation['title'],
                               'grounded_segments': citation.get('grounded_segments', [])})
        except (requests.RequestException, ValueError, OSError) as error:
            source_cache[citation['url']] = error
            source['note'] = source_failure_note(error)
            if isinstance(error, requests.RequestException) and error.request is not None:
                source['failed_url'] = error.request.url
        sources.append(source)
    checks = []
    try:
        # Remove only presentation markup/citation markers, never factual words.
        text = re.sub(r'\[([^\]]+)\]\(https?://[^\s)]+\)', r'\1', generated['answer'])
        text = re.sub(r'\[\d+(?:\s*,\s*\d+)*\]', '', text)
        text = text.replace('**', '')
        statements = prepare_web_claims(text, chunks)
    except ValueError:
        return {'verdict': 'UNVERIFIED', 'checks': [], 'sources': sources,
                'warning': 'Answer has too many statements to check. Ask a narrower question.'}
    for claim in statements:
        statement = claim['statement']
        model_statement = normalize_acronym_claim(normalize_slide_text(statement))
        evidence = []
        candidates = retrieve_web_passages(chunks, statement, question)
        for candidate in candidates:
            excerpt = candidate['excerpt']
            model_context = normalize_slide_text(candidate.get('model_text', excerpt))
            try:
                validate_pair(model_context, model_statement)
            except Exception as error:
                if getattr(error, 'status_code', None) == 400:
                    continue
                raise
            result = verify(request_class(context=model_context, response=model_statement)).model_dump()
            evidence.append({**candidate, 'model_context': model_context,
                             'text_normalized': model_context != excerpt, **result})
            if result['verdict'] == 'PASS':
                break
        # Display supporting evidence first, rather than the order in which
        # candidates happened to be checked. Retain rejected passages for review.
        evidence.sort(key=lambda e: (e['verdict'] == 'PASS', e.get('direct_topic_match', False),
                                      e.get('retrieval_score', 0), e['pass_probability']), reverse=True)
        verdict = 'PASS' if any(e['verdict'] == 'PASS' for e in evidence) else ('BLOCK' if evidence else 'UNVERIFIED')
        checks.append({**claim, 'statement': statement, 'model_statement': model_statement,
                       'verdict': verdict, 'evidence': evidence,
                       'missing_evidence_terms': missing_evidence_terms(statement, chunks)})
    verdict = 'BLOCK' if any(c['verdict'] == 'BLOCK' for c in checks) else ('UNVERIFIED' if not checks or any(c['verdict'] == 'UNVERIFIED' for c in checks) else 'PASS')
    return {'verdict': verdict, 'checks': checks, 'sources': sources,
            'coverage_gaps': [{'statement': c['statement'], 'terms': c['missing_evidence_terms']}
                              for c in checks if c['missing_evidence_terms']],
            'warning': 'Checks use retrieved web text, not an independent truth database. Sources may be wrong, incomplete or inaccessible. No evidence is not proof of falsehood.'}
