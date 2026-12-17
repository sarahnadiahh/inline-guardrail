"""Fetch cited public web pages, then independently check retrieved passages."""
import ipaddress
import socket
import time
import re
from difflib import SequenceMatcher
from html.parser import HTMLParser
from urllib.parse import urlsplit, urljoin

import requests
from pdf_evidence import retrieve, normalize_slide_text, normalize_acronym_claim, topic_words
from evidence_passages import text_passages, sentence_spans
from table_structure import resolve_table
from source_names import source_name_aliases, normalize_source_names, unresolved_source_names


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
        if tag in ('td', 'th') and self.stack[-1]['tag'] in ('td', 'th'):
            self.stack.pop()
        if tag == 'tr':
            for index in range(len(self.stack) - 1, 0, -1):
                if self.stack[index]['tag'] == 'table':
                    break
                if self.stack[index]['tag'] == 'tr':
                    del self.stack[index:]
                    break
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
                # Pages can have several sibling main/article regions. Keep all
                # outer regions instead of silently selecting only the largest.
                selected = {id(node) for node in meaningful}
                outer = []
                def gather(node):
                    if isinstance(node, str) or self._hidden(node):
                        return
                    if id(node) in selected:
                        outer.append(node)
                        return
                    for child in node['children']:
                        gather(child)
                gather(self.root)
                return outer[0] if len(outer) == 1 else {'tag': 'main', 'attrs': {}, 'children': outer}
        return self.root

    @property
    def page_title(self):
        """Read the document's literal title, independently of provider citations."""
        def find(node):
            if isinstance(node, str):
                return ''
            if node['tag'] == 'title':
                return ' '.join(self._render(node, False).split())
            return next((value for child in node['children'] if (value := find(child))), '')
        return find(self.root)

    @property
    def parts(self):
        selected = self._content_root()
        text = self._render(selected, selected is not self.root)
        return [' '.join(line.split()) for line in text.splitlines() if line.strip()]

    @property
    def block_passages(self):
        """Keep actual heading context with bounded paragraph/list/quote spans."""
        passages, headings = [], {}
        def visit(node):
            if isinstance(node, str) or self._hidden(node) or len(passages) >= 400:
                return
            scope = dict(headings) if node['tag'] in ('main', 'article') else None
            if re.fullmatch(r'h[1-6]', node['tag']):
                level = int(node['tag'][1])
                for old in list(headings):
                    if old >= level:
                        del headings[old]
                headings[level] = ' '.join(self._render(node, True).split())
            children = [c for c in node['children'] if isinstance(c, dict)]
            leaf_div = node['tag'] in ('div', 'section') and not children
            if node['tag'] in ('p', 'li', 'dd', 'blockquote') or leaf_div:
                body = ' '.join(self._render(node, True).split())
                context = [headings[k] for k in sorted(headings)]
                remaining = 180 - len(' '.join(context).split())
                if remaining >= 20:
                    for passage in text_passages(body, max_words=remaining):
                        spans = list(dict.fromkeys(context + [passage['excerpt']]))
                        passages.append({'excerpt': '\n'.join(spans), 'source_spans': spans,
                            'passage_kind': 'web_block',
                            'transformation': 'Literal heading hierarchy with a bounded span from one content block.'})
                        if len(passages) >= 400:
                            break
                # Lists/tables retain their own row scope; do not duplicate their
                # entire nested contents as one record here.
                if node['tag'] in ('p', 'dd', 'blockquote'):
                    return
            for child in node['children']:
                visit(child)
            if scope is not None:
                headings.clear()
                headings.update(scope)
        visit(self._content_root())
        return passages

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
                rows = []
                def gather_rows(current, group):
                    if current['tag'] in ('thead', 'tbody', 'tfoot'):
                        group = id(current)
                    if current['tag'] == 'tr':
                        rows.append({'group': group, 'cells': [
                            {'text': ' '.join(self._render(c, True).split()),
                             'header': c['tag'] == 'th', 'scope': c['attrs'].get('scope', ''),
                             'rowspan': c['attrs'].get('rowspan', '1'),
                             'colspan': c['attrs'].get('colspan', '1')} for c in cells(current)]})
                        return
                    for child in current['children']:
                        if isinstance(child, dict) and child['tag'] != 'table' and not self._hidden(child):
                            gather_rows(child, group)
                gather_rows(node, id(node))
                for row in resolve_table(rows):
                    row_cells = row['cells']
                    value = ' | '.join(c['text'] for c in row_cells)
                    if row['is_header']:
                        if len(headers) < 2:
                            headers.append(value)
                        continue
                    spans = list(dict.fromkeys(s for s in context + headers + [value] if s.strip()))
                    excerpt = '\n'.join(spans)
                    if 3 <= len(excerpt.split()) <= 160:
                        passages.append({'excerpt': excerpt, 'source_spans': spans, 'passage_kind': 'web_table_row',
                                         'table_cells': row_cells,
                                         'model_text': '\n'.join(context + [
                                             '; '.join((c['column_label'] + ': ' if c['column_label'] else '') + c['text']
                                                       for c in row_cells if c['text'])]),
                                         'transformation': 'Literal headings and column labels with one table row; explicit merged cells resolved with source coordinates.'})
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
    """Use the same bounded literal spans as PDF text, with adjacent blocks."""
    chunks = text_passages(text)
    lines = [m for m in re.finditer(r'[^\r\n]+', text) if m.group().strip()]
    seen = {c['excerpt'] for c in chunks}
    for index, line in enumerate(lines):
        for width in (1, 2):
            if index + width > len(lines):
                continue
            excerpt = text[line.start():lines[index + width - 1].end()].strip()
            if 3 <= len(excerpt.split()) <= 160 and excerpt not in seen:
                passage = {'excerpt': excerpt, 'passage_kind': 'web_paragraph'}
                sections = [c for c in chunks if c.get('passage_kind') == 'section' and c.get('source_heading')
                            and c['source_start'] <= line.start() and c['source_end'] >= lines[index + width - 1].end()]
                if sections:
                    section = min(sections, key=lambda c: c['source_end'] - c['source_start'])
                    heading = section['source_heading']
                    model_text = heading + '\n' + excerpt
                    if heading not in excerpt and len(model_text.split()) <= 180:
                        passage.update(source_heading=heading, model_text=model_text,
                                       heading_start=section['heading_start'], heading_end=section['heading_end'],
                                       transformation='Literal containing section heading retained with fallback paragraph.')
                chunks.append(passage)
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


def explicit_clause_parts(sentence):
    """Expose positive standalone clauses without discarding their relationship.

    Reject quotation/reporting, modal, conditional and negative scope. The
    original statement must still be checked; these parts cannot prove timing
    or causality on their own.
    """
    if re.search(r'["\u201c\u201d;]|\b(?:if|unless|either|neither|not|never|only|may|might|could|would|said|says|reported|claims|believes)\b', sentence, re.I):
        return None
    pieces = re.split(r'\s+(while|because|after)\s+', sentence.rstrip('.'), flags=re.I)
    if len(pieces) != 3:
        return None
    clauses = [pieces[0].strip().rstrip(','), pieces[2].strip()]
    predicate = r'(?:is|are|was|were|has|have|had|continues|continue|promotes|promote|works|worked|served|serves|performed|performs|remains|remain|paused|resumed)'
    if not all(re.fullmatch(r'[A-Z][\w\u2019\x27-]*(?:\s+[A-Z][\w\u2019\x27-]*){0,5}\s+' + predicate + r'\s+.+', c) for c in clauses):
        return None
    return pieces[1].lower(), [c + '.' for c in clauses]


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
    boundaries = {a for a, _ in sentence_spans(answer) if a}
    for boundary in re.finditer(r'\n+|(?<=[.!?])\s+(?=[A-Z])', answer):
        if '\n' not in boundary[0] and boundary.start() - 1 in protected:
            continue
        if '\n' not in boundary[0] and boundary.end() not in boundaries:
            continue
        sentences.append(answer[start:boundary.start()])
        start = boundary.end()
    sentences.append(answer[start:])
    prepared = []
    for sentence in sentences:
        sentence = re.sub(r'^\s*(?:[-*\u2022\u2013\u2014]\s*|\d+[.)]\s+)', '', sentence).strip()
        if not sentence:
            continue
        compound = explicit_clause_parts(sentence)
        if compound:
            relation, parts = compound
            prepared.append({'statement': sentence, 'compound_relation': relation,
                             'clause_statements': parts,
                             'claim_normalization': 'Original relationship retained for verification; clause checks are additional.'})
            prepared.extend({'statement': part, 'original_statement': sentence,
                             'clause_role': 'additional_fact_check', 'compound_relation': relation}
                            for part in parts)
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


def _rank_web_passages(chunks, statement, question, limit=3, candidate_filter=None):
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
    # Generic record identity: the literal row label before a parenthetical,
    # table delimiter, or field separator. This applies to catalogues, people,
    # course lists and dated works without interpreting the claim's predicate.
    keyed = []
    for candidate in candidates:
        if candidate.get('passage_kind') not in ('web_list_item', 'web_table_row', 'web_person_record'):
            continue
        row = candidate.get('source_spans', [''])[-1]
        if candidate.get('table_cells'):
            # Use the first nonnumeric cell as the record label;
            # leading year/ordinal cells are attributes, not row identity.
            key = next((c['text'] for c in candidate['table_cells']
                        if re.search(r'[A-Za-z]', c['text'])), '')
        else:
            key = re.split(r'\s*[(:|]\s*', row, maxsplit=1)[0].strip()
        if len(topic_words(key)) >= 2 and re.search(r'(?<!\w)' + re.escape(key) + r'(?!\w)', statement, re.I):
            keyed.append((key.lower(), candidate))
    # Record-local fields constrain only their own source page. A brief listing
    # must not suppress a different source that documents additional details.
    by_url = {}
    for key, candidate in keyed:
        by_url.setdefault(candidate.get('url'), []).append((key, candidate))
    constrained = {url: [candidate for _, candidate in rows]
                   for url, rows in by_url.items() if len({key for key, _ in rows}) == 1}
    if constrained:
        candidates = [c for c in candidates if c.get('url') not in constrained
                      or c in constrained[c.get('url')]]
    if candidate_filter is not None:
        candidates = [c for c in candidates if candidate_filter(c)]
    def number_coverage(candidate):
        value = normalize_number_terms(candidate.get('model_text', candidate['excerpt']))
        words = set(topic_words(value))
        subject = terms - numbers
        if len(subject.intersection(words)) < min(2, len(subject)):
            return 0
        return len(numbers.intersection(re.findall(r'\b\d+(?:\.\d+)?\b', value)))
    # A number is useful only alongside claim terms; then full-claim coverage
    # precedes generic heading matches. This is relevance, not support. Contradictory rows
    # and wrong-year source entries remain eligible for the unchanged verifier.
    candidates.sort(key=lambda c: (number_coverage(c), coverage(c), c['retrieval_score']), reverse=True)
    unique, seen = [], set()
    pool = []
    for candidate in candidates:
        # Keep independent sources even when their excerpts happen to match.
        canonical = (candidate.get('url'), normalize_slide_text(candidate['excerpt']).lower())
        if canonical not in seen:
            pool.append(candidate)
            seen.add(canonical)
    covered = set()
    used_urls = set()
    while pool and len(unique) < limit:
        def added_coverage(candidate):
            words = set(topic_words(normalize_number_terms(candidate.get('model_text', candidate['excerpt']))))
            additions = (terms & words) - covered
            # Preserve the strongest full-claim match first. Subsequent slots
            # seek new factual details instead of nested copies of that span.
            return (len(additions & numbers), len(additions),
                    candidate.get('url') not in used_urls,
                    number_coverage(candidate), coverage(candidate), candidate['retrieval_score'])
        candidate = candidates[0] if not unique else max(pool, key=added_coverage)
        pool.remove(candidate)
        unique.append(candidate)
        covered.update(terms & set(topic_words(normalize_number_terms(candidate.get('model_text', candidate['excerpt'])))))
        used_urls.add(candidate.get('url'))
    return unique


def retrieve_web_passages(chunks, statement, question, limit=3, candidate_filter=None):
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
    primary = _rank_web_passages(aligned, statement, question, limit, candidate_filter) if aligned else []
    general = _rank_web_passages(chunks, statement, question, limit, candidate_filter)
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
                block_passages = []
                page_title = ''
                if 'html' in content_type:
                    parser = TextExtractor(); parser.feed(text); text = '\n'.join(parser.parts)
                    page_title = parser.page_title
                    table_passages = parser.table_passages
                    person_passages = parser.person_passages
                    labelled_passages = parser.labelled_passages
                    list_passages = parser.list_passages
                    block_passages = parser.block_passages
                if len(text.strip()) < 60:
                    raise ValueError('Not enough readable text on this source.')
                return {'url': url, 'text': text[:100_000], 'page_title': page_title, 'table_passages': table_passages,
                        'structured_passages': table_passages + person_passages + labelled_passages + list_passages + block_passages}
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
    terms = {w for w in topic_words(normalize_number_terms(statement))
             if re.fullmatch(r'[a-z]{3,}|\d+', w)} - GAP_STOP
    corpus = {w for chunk in chunks for w in topic_words(normalize_number_terms(chunk.get('model_text', chunk['excerpt'])))}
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


def claim_ordered_table_context(candidate, statement):
    """Put claim-related column labels first without dropping or changing cells.

    Label similarity is used only for ordering, never to equate entities or
    values. In particular, matching the claimed number is not a ranking signal.
    """
    cells = candidate.get('table_cells', [])
    original = candidate.get('model_text', candidate['excerpt'])
    if not cells or not any(c.get('column_label') for c in cells):
        return original
    words = set(topic_words(statement)) - GAP_STOP
    def relevance(cell):
        labels = set(topic_words(cell.get('column_label', ''))) - GAP_STOP
        return sum(max((SequenceMatcher(None, label, word).ratio()
                        for word in words if len(word) >= 4), default=0)
                   for label in labels if len(label) >= 4)
    ordered = sorted(cells, key=relevance, reverse=True)
    # Literal headings remain in their original order, separate from row fields.
    context = candidate.get('source_spans', [])[:-1]
    # source_spans also contains a combined header row; the labelled cells carry
    # these labels already. Retain it as well so no source context is omitted.
    fields = '; '.join((c['column_label'] + ': ' if c.get('column_label') else '') + c['text']
                       for c in ordered if c['text'])
    return '\n'.join(context + [fields])


def edition_relevance_gaps(statement, candidate):
    """Reject a different explicitly named edition, not a disputed event date.

    A title-like name immediately followed by a year identifies the requested
    edition. Ordinary date assertions ("hosted in 2021") do not. Only literal
    source headings/short lines can establish a conflicting edition.
    """
    token = r'[A-Z][A-Za-z\u2019\x27-]*'
    named_year = re.compile(r'\b(' + token + r'(?:\s+' + token + r'){0,5})\s+((?:19|20)\d{2})\b')
    months = set('january february march april may june july august september october november december'.split())
    targets = [(set(topic_words(m[1])), m[2]) for m in named_year.finditer(statement)
               if not months.intersection(m[1].lower().split())]
    if not targets:
        return []
    context = candidate.get('model_text', candidate['excerpt'])
    headings = list(candidate.get('source_spans', [])[:-1]) + candidate.get('edition_headings', [])
    headings += [candidate.get('source_heading', '')]
    headings += candidate['excerpt'].splitlines()[:5]
    for heading in headings:
        if not heading or len(heading.split()) > 14 or re.search(r'[.!?;]', heading):
            continue
        match = named_year.search(heading)
        if not match or months.intersection(heading.lower().split()):
            continue
        heading_terms = set(topic_words(heading))
        for terms, year in targets:
            if terms.intersection(heading_terms) and match[2] != year and not re.search(r'\b' + year + r'\b', context):
                return [year]
    return []


def subject_relevance_gaps(statement, candidate, names=None):
    """Conservative literal subject gate, independent of the claim's answer.

    Only gate a clearly named subject before an explicit predicate. Do not
    require agreement with its claimed members, dates, roles or other values.
    Headings count only when extracted as actual source text, never URL/title
    metadata or provider grounding prose.
    """
    edition_gaps = edition_relevance_gaps(statement, candidate)
    if edition_gaps:
        return edition_gaps
    match = re.match(r'^\s*(.+?)\s+(?:is|are|was|were|has|have|had|served|serves|hosted|hosts|'
                     r'played|plays|worked|works|released|releases|contains|contain|includes|include|'
                     r'ranked|ranks|appeared|starred|voiced|directs|chairs)\b', statement, re.I)
    if not match:
        return []
    subject = re.sub(r'^(?:the|an?)\s+', '', match[1], flags=re.I)
    # In a membership assertion the group, not the claimed member list, is
    # the retrieval anchor. This applies to organizations of any name.
    subject = re.sub(r'^(?:members?|players?|employees?|founders?)\s+of\s+(?:the\s+)?', '', subject, flags=re.I)
    subject = normalize_source_names(subject, names or {})[0]
    parts = subject.split()
    if not 1 <= len(parts) <= 6 or not any(re.match(r'[A-Z]', p) for p in parts):
        return []
    if any(not (re.match(r'[A-Z]', p) or p.lower() in ('of', 'and', 'the', 'de', 'van', 'von')) for p in parts):
        return []  # Ambiguous/descriptive subjects continue through normal NLI.
    terms = set(topic_words(subject)) - GAP_STOP
    context = candidate.get('model_text', candidate['excerpt'])
    context = normalize_source_names(context, names or {})[0]
    words = set(topic_words(context))
    # This is a gross-mismatch filter, not entity resolution. A supported
    # abbreviation/short name may omit some words; identity is audited separately.
    return sorted(terms) if terms and not terms.intersection(words) else []


def check_web_answer(generated, question, verify, request_class, validate_pair, source_cache=None, max_sources=4):
    source_cache = {} if source_cache is None else source_cache
    sources = []; chunks = []; seen = set(); name_maps = {}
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
            name_maps[fetched['url']] = source_name_aliases(fetched['text'])
            # Legacy pages sometimes encode their edition heading as plain
            # text rather than an h-tag. Propagate only unambiguous literal
            # title-shaped year lines; multi-edition pages stay passage-local.
            edition_headings = [line.strip() for line in fetched['text'].splitlines()
                if re.fullmatch(r'[A-Z][A-Za-z\u2019\x27 -]{1,100}\s+(?:19|20)\d{2}(?:\s+[A-Z][A-Za-z-]*){0,5}', line.strip())]
            if len({year for heading in edition_headings for year in re.findall(r'\b(?:19|20)\d{2}\b', heading)}) != 1:
                edition_headings = []
            document_title = re.split(r'[|\uff5c]', fetched.get('page_title', ''), maxsplit=1)[0].strip()
            if re.fullmatch(r'[A-Z][A-Za-z\u2019\x27 -]{1,100}\s+(?:19|20)\d{2}(?:\s+[A-Z][A-Za-z-]*){0,5}', document_title):
                edition_headings = [document_title]
            for chunk in web_passages(fetched['text']) + fetched.get('structured_passages', fetched.get('table_passages', [])):
                chunks.append({**{k:v for k,v in chunk.items() if k != 'page'},
                               'url': fetched['url'], 'title': citation['title'],
                               'edition_headings': edition_headings,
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
        unresolved = []
        relevant = [c for c in chunks if not subject_relevance_gaps(statement, c, name_maps.get(c['url']))]
        candidates = retrieve_web_passages(chunks, statement, question,
            candidate_filter=lambda c: not subject_relevance_gaps(statement, c, name_maps.get(c['url'])))
        for candidate in candidates:
            excerpt = candidate['excerpt']
            model_context = normalize_slide_text(claim_ordered_table_context(candidate, statement))
            names = name_maps.get(candidate['url'], {})
            identity_gaps = unresolved_source_names(model_statement, names)
            if identity_gaps:
                unresolved.extend(identity_gaps)
                continue
            pair_statement, claim_names = normalize_source_names(model_statement, names)
            relevant_names = {c['full_name']: c['short_name'] for c in claim_names}
            model_context, context_names = normalize_source_names(model_context, relevant_names)
            try:
                validate_pair(model_context, pair_statement)
            except Exception as error:
                if getattr(error, 'status_code', None) == 400:
                    continue
                raise
            result = verify(request_class(context=model_context, response=pair_statement)).model_dump()
            evidence.append({**candidate, 'model_context': model_context,
                             'model_statement': pair_statement, 'name_normalization': claim_names + context_names,
                             'text_normalized': model_context != excerpt, **result})
            if result['verdict'] == 'PASS':
                break
        # Display supporting evidence first, rather than the order in which
        # candidates happened to be checked. Retain rejected passages for review.
        evidence.sort(key=lambda e: (e['verdict'] == 'PASS', e.get('direct_topic_match', False),
                                      e.get('retrieval_score', 0), e['pass_probability']), reverse=True)
        verdict = 'PASS' if any(e['verdict'] == 'PASS' for e in evidence) else ('BLOCK' if evidence else 'UNVERIFIED')
        checks.append({**claim, 'statement': statement, 'model_statement': model_statement,
                       'unresolved_names': unresolved,
                       'identity_note': 'One or more source pages did not establish the requested full-name identity.' if unresolved else '',
                       'relevance_note': 'No retrieved passage matched the named subject or requested edition; unrelated passages were excluded.' if chunks and not relevant else '',
                       'verdict': verdict, 'evidence': evidence,
                       'missing_evidence_terms': sorted(set(missing_evidence_terms(statement, chunks)) |
                           set(missing_evidence_terms(statement, candidates)))})
    verdict = 'BLOCK' if any(c['verdict'] == 'BLOCK' for c in checks) else ('UNVERIFIED' if not checks or any(c['verdict'] == 'UNVERIFIED' for c in checks) else 'PASS')
    return {'verdict': verdict, 'checks': checks, 'sources': sources,
            'coverage_gaps': [{'statement': c['statement'], 'terms': c['missing_evidence_terms']}
                              for c in checks if c['missing_evidence_terms']],
            'warning': 'Checks use retrieved web text, not an independent truth database. Sources may be wrong, incomplete or inaccessible. No evidence is not proof of falsehood.'}
