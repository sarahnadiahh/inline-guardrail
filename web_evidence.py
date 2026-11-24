"""Fetch cited public web pages, then independently check retrieved passages."""
import ipaddress
import socket
import time
from html.parser import HTMLParser
from urllib.parse import urlsplit, urljoin

import requests
from pdf_evidence import chunks_for_pages, retrieve, split_statements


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
    def __init__(self):
        super().__init__(); self.parts = []; self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style', 'noscript', 'svg', 'nav', 'footer', 'header'):
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in ('script', 'style', 'noscript', 'svg', 'nav', 'footer', 'header'):
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden and data.strip():
            self.parts.append(data.strip())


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
                text = bytes(data).decode(response.encoding or 'utf-8', errors='replace')
                if 'html' in content_type:
                    parser = TextExtractor(); parser.feed(text); text = '\n'.join(parser.parts)
                if len(text.strip()) < 60:
                    raise ValueError('Not enough readable text on this source.')
                return {'url': url, 'text': text[:100_000]}
    raise ValueError('Too many source redirects.')


def check_web_answer(generated, question, verify, request_class, validate_pair):
    sources = []; chunks = []; seen = set()
    for citation in generated['sources']:
        if citation['url'] in seen:
            continue
        seen.add(citation['url'])
        if len(sources) >= 4:
            break
        source = {**citation, 'status': 'unavailable'}
        try:
            fetched = fetch_source(citation['url'])
            source.update(url=fetched['url'], status='retrieved')
            for chunk in chunks_for_pages([{'page': 1, 'text': fetched['text']}]):
                chunks.append({'excerpt': chunk['excerpt'], 'url': fetched['url'], 'title': citation['title']})
        except (requests.RequestException, ValueError, OSError):
            source['note'] = 'Could not retrieve readable source text.'
        sources.append(source)
    checks = []
    try:
        statements = split_statements(generated['answer'])
    except ValueError:
        return {'verdict': 'UNVERIFIED', 'checks': [], 'sources': sources,
                'warning': 'Answer has too many statements to check. Ask a narrower question.'}
    for statement in statements:
        evidence = []
        candidates = retrieve(chunks, statement, question)
        for candidate in candidates:
            excerpt = candidate['excerpt']
            try:
                validate_pair(excerpt, statement)
            except Exception as error:
                if getattr(error, 'status_code', None) == 400:
                    continue
                raise
            result = verify(request_class(context=excerpt, response=statement)).model_dump()
            evidence.append({**candidate, **result})
        verdict = 'PASS' if any(e['verdict'] == 'PASS' for e in evidence) else ('BLOCK' if evidence else 'UNVERIFIED')
        checks.append({'statement': statement, 'verdict': verdict, 'evidence': evidence})
    verdict = 'BLOCK' if any(c['verdict'] == 'BLOCK' for c in checks) else ('UNVERIFIED' if not checks or any(c['verdict'] == 'UNVERIFIED' for c in checks) else 'PASS')
    return {'verdict': verdict, 'checks': checks, 'sources': sources,
            'warning': 'Checks use retrieved web text, not an independent truth database. Sources may be wrong, incomplete or inaccessible. No evidence is not proof of falsehood.'}
