"""Offline passage prototype. Not used by the production PDF workflow."""
import re


def boundary_candidates(pages, max_words=140):
    """Keep literal spans, splitting only at paragraph/sentence boundaries.

    Oversized sentences are retained rather than cut mid-sentence; the caller
    must still validate model token limits. This is not PDF layout recovery.
    """
    candidates=[]
    for page in pages:
        text=page['text']
        cuts=[0]+[m.end() for m in re.finditer(r'\n[ \t]*\n+|(?<=[.!?])\s+(?=[A-Z“\"])',text)]+[len(text)]
        units=[]
        for start,end in zip(cuts,cuts[1:]):
            while start<end and text[start].isspace():start+=1
            while end>start and text[end-1].isspace():end-=1
            if end>start:units.append((start,end))
        seen=set()
        def add(start,end,kind):
            excerpt=text[start:end]
            if len(excerpt.split())<5 or excerpt in seen:return
            seen.add(excerpt)
            candidates.append(dict(page=page['page'],excerpt=excerpt,passage_kind=kind,
                                   source_start=start,source_end=end))
        for index,(start,end) in enumerate(units):
            add(start,end,'complete_boundary_unit')
            # Include neighbouring complete units to retain pronouns and reasons.
            for _,following_end in units[index+1:]:
                if len(text[start:following_end].split())>max_words:break
                end=following_end
            add(start,end,'complete_boundary_window')
    return candidates
