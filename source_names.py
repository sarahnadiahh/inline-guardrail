"""Conservative source-grounded full/short person-name consistency.

No external identity lookup, filename inference, fuzzy spelling match or
classifier-score feedback. Ambiguous/unsupported names remain unchanged.
"""
import re

TOKEN = r'(?:[A-Z]\.|[A-Z\u00c0-\u00d6\u00d8-\u00de][^\W\d_]*(?:[\x27\u2019-][^\W\d_]+)*)'
RUN = re.compile(r'(?<!\w)' + TOKEN + r'(?:[ \t]+(?:(?:de|del|van|von|da|di|al|bin)[ \t]+)?' + TOKEN + r'){1,4}')
NOT_NAMES = set('The This That These Those His Her Their Our Your Its In On At From To And Or But While '
                'Of For With Without By Into Over Under As A An I We You He She It They '
                'Chapter Section Lecture Course University College Department Institute School '
                'Interface System Systems Drive Memory Network Service Company Group '
                'Years Year Period Music Symphony Concerto States Edition Programming '
                'January February March April May June July August September October November December'.casefold().split())


class NameAliases(dict):
    def __init__(self, values, owners, source_text):
        super().__init__(values)
        self.owners = owners
        self.source_text = source_text


def _person_context(full, source):
    """Require attached biographical language, not capitalization or dates alone.

    Inspect only a name's own clause so nearby people's pronouns do not type
    an event, organization or product as a person.
    """
    short = full.split()[-1]
    mention = r'(?<!\w)(?:' + re.escape(full) + '|' + re.escape(short) + r')(?!\w)'
    personal = (
        r"(?:\s+(?:(?:was|is|were)\s+)?born\b|\s+died\b|"
        r"[\x27\u2019]s\s+(?:death|birth|wife|husband|father|mother|family)\b|"
        r"\s+(?:wrote|painted|composed|married)\b|"
        r"\s+(?:was|is|became|worked as)\s+(?:an?\s+)?"
        r"(?:composer|musician|painter|writer|actor|singer|worker|violinist)\b)"
    )
    if re.search(mention + personal, source, re.I):
        return True
    # Pronouns must belong to the same clause as the mention. Commas and
    # conjunctions terminate this conservative fallback.
    for match in re.finditer(mention, source, re.I):
        clause = re.split(r'[.!?;,]|\b(?:but|while|and)\b', source[match.end():match.end()+180], maxsplit=1, flags=re.I)[0]
        if re.search(r'\b(?:his|her|he|she)\b', clause, re.I):
            return True
    return False


def source_name_aliases(text):
    """Find supported full names and independently used unique short forms.

    Require a full name in a short source line or before biographical years,
    plus attached person-specific source language.
    Two-part names require biographical years; untyped two-word phrases are
    intentionally left alone. The same short form must appear independently.
    """
    names = set()
    normalized = re.sub(r'[\r\n]+', '\n', text)
    for line in normalized.splitlines():
        for match in RUN.finditer(line):
            full = ' '.join(match[0].split())
            words = full.split()
            if any(w.casefold().rstrip('.') in NOT_NAMES for w in words):
                continue
            tail = line[match.end():]
            dated = bool(re.match(r'\s*\(\s*\d{4}\s*[-\u2013\u2014~]\s*\d{4}\s*\)', tail))
            short_line = len(line.split()) <= 16 and not tail.strip(' \t:')
            if dated or (len(words) >= 3 and short_line):
                names.add(full)
    # Biographical names may wrap across PDF lines. Audit these too, especially
    # so two family members sharing a short form cannot be silently merged.
    source = ' '.join(text.split())
    for match in RUN.finditer(source):
        full = ' '.join(match[0].split())
        if (not any(w.casefold().rstrip('.') in NOT_NAMES for w in full.split()) and
                re.match(r'\s*\(\s*\d{4}\s*[-\u2013\u2014~]\s*\d{4}\s*\)', source[match.end():])):
            names.add(full)
    if len(names) > 200:
        return {}  # Do not resolve identities after an incomplete ambiguity audit.
    # Audit all candidates sharing a surname if that surname has person
    # evidence. This retains family ambiguity without typing event titles.
    person_shorts = {full.split()[-1].casefold() for full in names if _person_context(full, source)}
    names = {full for full in names if full.split()[-1].casefold() in person_shorts}
    # Flattened member lists can concatenate two people. If both multiword
    # halves occur independently elsewhere, never treat the run as one person.
    for full in list(names):
        words = full.split()
        full_spans = [(m.start(), m.end()) for m in re.finditer(re.escape(full), source)]
        def occurs_independently(part):
            return any(not any(a <= m.start() and m.end() <= b for a, b in full_spans)
                       for m in re.finditer(r'(?<!\w)' + re.escape(part) + r'(?!\w)', source))
        if any(occurs_independently(' '.join(words[:i])) and occurs_independently(' '.join(words[i:]))
               for i in range(2, len(words) - 1)):
            names.discard(full)
    spans = []
    owners = {}
    for full in names:
        short = full.split()[-1]
        owners.setdefault(short.casefold(), set()).add(full.casefold())
        pattern = r'(?<!\w)' + r'\s+'.join(re.escape(w) for w in full.split()) + r'(?!\w)'
        spans.extend((m.start(), m.end()) for m in re.finditer(pattern, source, re.I))
    aliases = {}
    for full in sorted(names):
        short = full.split()[-1]
        if len(owners[short.casefold()]) != 1 or len(short.rstrip('.')) < 3:
            continue
        independent = any(not any(a <= m.start() and m.end() <= b for a, b in spans)
                          for m in re.finditer(r'(?<!\w)' + re.escape(short) + r'(?!\w)', source))
        if independent:
            aliases[full] = short
    return NameAliases(aliases, owners, source)


def unresolved_source_names(claim, aliases):
    """Do not let an unestablished full name borrow another person's short form."""
    owners = getattr(aliases, 'owners', {})
    unresolved = []
    leads = NOT_NAMES | {'during', 'before', 'after', 'both', 'unlike', 'although', 'when'}
    for match in RUN.finditer(claim):
        words = match[0].split()
        while words and words[0].casefold() in leads:
            words.pop(0)
        if len(words) < 2:
            continue
        words[-1] = re.sub(r'[\x27\u2019]s$', '', words[-1])
        short = words[-1].casefold()
        value = ' '.join(words)
        # A literal source mention cannot be rejected merely because a
        # conservative heading recognizer did not classify it as a full name.
        if re.search(r'(?<!\w)' + re.escape(value) + r'(?!\w)', getattr(aliases, 'source_text', ''), re.I):
            continue
        def compatible_initials(full):
            parts = full.split()
            return len(parts) == len(words) and all(
                a.casefold() == b.casefold() or
                (a.endswith('.') or b.endswith('.')) and a[0].casefold() == b[0].casefold()
                for a, b in zip(parts, words))
        if (short in owners and value.casefold() not in owners[short]
                and not any(compatible_initials(full) for full in owners[short])):
            unresolved.append({'mention': value, 'source_names': sorted(owners[short]),
                               'reason': 'The supplied source does not establish this full-name/short-form identity.'})
    return unresolved


def normalize_source_names(text, aliases):
    """Only replace complete source-confirmed names; preserve all other text."""
    used = []
    for full in sorted(aliases, key=len, reverse=True):
        short = aliases[full]
        pattern = r'(?<!\w)' + r'\s+'.join(re.escape(w) for w in full.split()) + r'(?!\w)'
        text, count = re.subn(pattern, lambda _: short, text, flags=re.I)
        if count:
            used.append({'full_name': full, 'short_name': short,
                         'basis': 'Full name and independent unique short form in supplied source.'})
    return text, used
