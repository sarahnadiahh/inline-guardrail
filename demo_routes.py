"""Local presentation interface; credentials stay on the Python server."""
import os
import base64
import binascii
import time
from pathlib import Path
from urllib.parse import urlsplit
import re

import requests
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from gemini_guardrail import generate_answer, read_local_settings, list_text_models
from pdf_evidence import check_pdf_answer, extract_pages, MAX_BYTES
from web_evidence import check_web_answer, select_claim_sources, missing_evidence_terms

ROOT = Path(__file__).resolve().parent


class DemoRequest(BaseModel):
    context: str = Field(min_length=1, max_length=8000)
    question: str = Field(default="", max_length=1000)
    answer: str = Field(default="", max_length=4000)
    mode: str = Field(pattern="^(gemini|manual)$", default="gemini")
    model: str | None = Field(default=None, pattern=r"^gemini-[A-Za-z0-9._-]+$", max_length=150)


class PDFRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=250)
    pdf_base64: str = Field(min_length=1, max_length=16 * 1024 * 1024)
    answer: str = Field(default='', max_length=8000)
    question: str = Field(default='', max_length=1000)
    model: str | None = Field(default=None, pattern=r'^gemini-[A-Za-z0-9._-]+$', max_length=150)


class WebRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    model: str | None = Field(default=None, pattern=r'^gemini-[A-Za-z0-9._-]+$', max_length=150)


def gemini_settings():
    settings = read_local_settings(ROOT / ".env")
    key = settings.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", "")).strip()
    model = settings.get("GEMINI_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-4-hydrogen"
    if not key or key == "PASTE_YOUR_KEY_HERE":
        raise HTTPException(503, "Add your Gemini API key to .env, then try again.")
    return key, model


def create_demo_router(verify, request_class, validate_pair):
    router = APIRouter()

    @router.get("/", include_in_schema=False)
    def home():
        return FileResponse(ROOT / "static" / "demo" / "index.html")

    @router.post('/v1/demo/web')
    def web_demo(request: WebRequest):
        start = time.perf_counter()
        question = request.question.strip()
        if not question:
            raise HTTPException(400, 'Enter a question to search for.')
        # Avoid spending provider quota when the local verifier is not ready.
        validate_pair('Source text.', 'Check.')
        try:
            key, default = gemini_settings()
            model = request.model or default
            generation_start = time.perf_counter()
            with requests.Session() as remote:
                generated = generate_answer(remote, key, model, '', question, web=True)
            # Cover the answer's distinct claims within the initial source budget,
            # rather than discarding a useful citation solely because it is fifth.
            generated = {**generated, 'sources': select_claim_sources(generated.get('sources', []),
                          [{'terms': missing_evidence_terms(generated['answer'], [])}])}
            generation_ms = round((time.perf_counter() - generation_start) * 1000, 2)
            search_queries = list(generated.get('search_queries', []))
            search_suggestions = [generated.get('search_html', '')]
            fallback = {'attempted': False}
            if generated['answer'].strip().rstrip('.') == 'INSUFFICIENT_INFORMATION':
                result = {'verdict': 'ABSTAIN', 'checks': [], 'sources': [],
                          'warning': 'Gemini declined to answer. No factual claim was checked.'}
            else:
                source_cache = {}
                result = check_web_answer(generated, question, verify, request_class, validate_pair,
                                          source_cache=source_cache)
                # One discovery round for unreadable citations OR a concrete topic
                # missing from fetched text. The classifier verdict is not the trigger.
                unreadable = not any(s['status'] == 'retrieved' for s in result['sources'])
                gaps = result.get('coverage_gaps', [])
                if unreadable or gaps:
                    fallback = {'attempted': True, 'reason': 'inaccessible_sources' if unreadable else 'coverage_gaps'}
                    unavailable = set()
                    for source in result['sources']:
                        if source['status'] == 'retrieved':
                            continue
                        title = source.get('title', '').strip()
                        host = urlsplit(source.get('failed_url', source['url'])).hostname
                        if (not host or host.endswith(('google.com', 'googleusercontent.com'))) and re.fullmatch(r'[A-Za-z0-9.-]+\.[A-Za-z]{2,}', title):
                            host = title
                        if host and not host.endswith(('google.com', 'googleusercontent.com')):
                            unavailable.add(host.removeprefix('www.'))
                    exclusions = ' '.join('-site:' + host for host in sorted(unavailable))
                    alternative_question = (
                        'Find alternative independent, publicly readable sources for this question: ' + question +
                        ('\nThe original cited pages could not be read. Avoid these sites: ' + ', '.join(sorted(unavailable)) if unreadable else '') +
                        ('\nFind evidence specifically for these claims and topics: ' +
                         '; '.join(g['statement'] + ' [missing: ' + ', '.join(g['terms']) + ']' for g in gaps[:4]) if gaps else '') +
                        '\nSearch separately for the missing dates, quantities, actions and causes in each claim. '
                        'Find pages that explicitly state those details, including contrary evidence. '
                        'A page mentioning the same subject or event is insufficient by itself. '
                        'Distinguish event dates from publication dates and venue opening dates. ' +
                        '\nThese exact pages were already inspected; find different pages rather than returning them again: ' +
                        ', '.join(s['url'] for s in result['sources']) +
                        '\nUse reliable reporting, institutional or encyclopedic sources on other domains. Search query constraints: ' + exclusions +
                        '\nThis draft needs verification, not agreement; it is not evidence: ' + generated['answer'])
                    try:
                        alternative_start = time.perf_counter()
                        with requests.Session() as remote:
                            alternative = generate_answer(remote, key, model, '', alternative_question, web=True)
                        generation_ms += round((time.perf_counter() - alternative_start) * 1000, 2)
                        search_queries.extend(alternative.get('search_queries', []))
                        search_suggestions.append(alternative.get('search_html', ''))
                        # Keep the original answer unchanged. Only new source URLs
                        # are taken from the alternative search, never its prose.
                        primary_sources = []
                        seen_urls = set()
                        for source in generated.get('sources', []):
                            if source['url'] not in seen_urls:
                                primary_sources.append(source)
                                seen_urls.add(source['url'])
                            if len(primary_sources) == 4:
                                break
                        # Remove already inspected URLs before applying the new
                        # source budget. Repeated citations must not crowd out
                        # a useful fifth result from the discovery response.
                        new_sources = [s for s in alternative.get('sources', []) if s['url'] not in seen_urls]
                        added_sources = [{**s, 'search_round': 'alternative'}
                                         for s in select_claim_sources(new_sources, gaps)]
                        evidence_request = {**generated, 'sources': primary_sources + added_sources}
                        result = check_web_answer(evidence_request, question, verify, request_class, validate_pair,
                                                  source_cache=source_cache, max_sources=8)
                        fallback['note'] = ('Additional sources were retrieved to check the original draft; earlier sources were retained.'
                                            if any(s.get('search_round') == 'alternative' and s['status'] == 'retrieved' for s in result['sources']) else
                                            'The additional search did not provide new readable evidence. The original draft and evidence checks were retained.')
                    except (RuntimeError, requests.RequestException, OSError, ValueError):
                        fallback['note'] = 'The additional evidence search was unavailable. The original draft and evidence checks were retained.'
            return {**result, 'answer': generated['answer'], 'source_kind': 'web',
                    'gemini_model': model, 'generation_ms': generation_ms,
                    'search_html': generated.get('search_html', ''),
                    'search_queries': list(dict.fromkeys(search_queries)),
                    'search_suggestions': [html for html in search_suggestions if html],
                    'fallback': fallback,
                    'total_ms': round((time.perf_counter() - start) * 1000, 2)}
        except RuntimeError as error:
            raise HTTPException(502, str(error)) from error
        except requests.RequestException as error:
            raise HTTPException(502, 'Could not reach Google Search through Gemini. Try again.') from error
        except (OSError, ValueError) as error:
            raise HTTPException(502, 'Could not read Gemini settings or its search response.') from error

    @router.post('/v1/demo/text')
    def text_demo(request: DemoRequest):
        start = time.perf_counter()
        context = request.context.strip()
        if not context:
            raise HTTPException(400, 'Add reference text first.')
        validate_pair('Source text.', 'Check.')
        answer = request.answer.strip()
        model = None
        generation_ms = None
        claims = None
        try:
            if request.mode == 'gemini':
                if not request.question.strip():
                    raise ValueError('Enter a question about the reference.')
                key, default = gemini_settings()
                model = request.model or default
                generation_start = time.perf_counter()
                with requests.Session() as remote:
                    generated = generate_answer(remote, key, model, context, request.question, structured=True)
                if not isinstance(generated, dict) or 'claims' not in generated or 'answer' not in generated:
                    raise RuntimeError('Gemini did not return structured claims. No answer was verified.')
                answer, claims = generated['answer'], generated['claims']
                generation_ms = round((time.perf_counter()-generation_start)*1000, 2)
            if not answer:
                raise ValueError('Enter an answer to check.')
            if answer.strip().rstrip('.') == 'INSUFFICIENT_INFORMATION':
                result = {'verdict':'ABSTAIN', 'answer':'The reference does not provide enough information.',
                          'checks':[], 'warning':'Gemini declined to answer. No factual claim was checked.'}
            else:
                result = check_pdf_answer(b'', answer, request.question, verify, request_class,
                                          validate_pair, pages=[{'page':1,'text':context}], structured_claims=claims)
                result['warning'] = 'Checked retrieved passages from your reference text. Missing support is not proof of falsehood.'
                for check in result['checks']:
                    for evidence in check['evidence']:
                        evidence.pop('page', None)
                        evidence['title'] = 'Reference text'
            return {**result, 'source_kind':'text', 'generation_ms':generation_ms, 'gemini_model':model,
                    'structured_claims':claims, 'total_ms':round((time.perf_counter()-start)*1000,2)}
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(502, str(error)) from error
        except requests.RequestException as error:
            raise HTTPException(502, 'Could not reach Gemini. Try again or use a local answer check.') from error
        except OSError as error:
            raise HTTPException(503, 'Could not read Gemini settings.') from error

    @router.post('/v1/demo/pdf')
    def pdf_demo(request: PDFRequest):
        start = time.perf_counter()
        try:
            data = base64.b64decode(request.pdf_base64, validate=True)
            if len(data) > MAX_BYTES:
                raise ValueError('Choose a PDF no larger than 12 MB.')
            pages = extract_pages(data)
            validate_pair('Source text.', 'Check.')
            answer = request.answer.strip()
            generation_ms = None
            model = None
            structured_claims = None
            if not answer:
                if not request.question.strip():
                    raise ValueError('Ask a question about the uploaded slides.')
                key, default = gemini_settings()
                model = request.model or default
                generation_start = time.perf_counter()
                with requests.Session() as remote:
                    generated = generate_answer(remote, key, model, '', request.question,
                                                pdf_data=request.pdf_base64, structured=True)
                if not isinstance(generated, dict) or 'claims' not in generated or 'answer' not in generated:
                    raise RuntimeError('Gemini did not return structured claims. No answer was verified.')
                answer = generated['answer']
                structured_claims = generated['claims']
                generation_ms = round((time.perf_counter() - generation_start) * 1000, 2)
            if answer.strip().rstrip('.') == 'INSUFFICIENT_INFORMATION':
                result = {'verdict': 'ABSTAIN', 'answer': 'The slides do not provide enough information.',
                          'checks': [], 'page_count': len(pages), 'unreadable_pages': [p['page'] for p in pages if not p['text']],
                          'warning': 'Gemini declined to answer. No factual claim was checked.'}
            else:
                result = check_pdf_answer(data, answer, request.question, verify, request_class,
                                          validate_pair, pages=pages, structured_claims=structured_claims)
            return {**result, 'filename': request.filename, 'generation_ms': generation_ms,
                    'gemini_model': model, 'structured_claims': structured_claims,
                    'total_ms': round((time.perf_counter() - start) * 1000, 2)}
        except (ValueError, binascii.Error) as error:
            raise HTTPException(400, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(502, str(error)) from error
        except requests.RequestException as error:
            raise HTTPException(502, 'Could not reach Gemini. Try again or choose another PDF-capable model.') from error
        except OSError as error:
            raise HTTPException(503, 'Could not read Gemini settings. Check the local .env file.') from error

    @router.get("/v1/demo/models")
    def available_models():
        try:
            key, default = gemini_settings()
            with requests.Session() as remote:
                models = list_text_models(remote, key)
            return {"models": models, "default": default,
                    "note": "Listed by Google; generation access, quota and availability may vary."}
        except RuntimeError as error:
            raise HTTPException(502, str(error)) from error
        except (requests.RequestException, OSError, ValueError) as error:
            raise HTTPException(502, "Could not load models. Try refreshing or use manual mode.") from error

    @router.post("/v1/demo")
    def demo(request: DemoRequest):
        start = time.perf_counter()
        if not request.context.strip():
            raise HTTPException(400, "Add some reference text first.")
        generation_ms = None
        model = None
        answer = request.answer.strip()
        if request.mode == "gemini":
            if not request.question.strip():
                raise HTTPException(400, "Enter a question for Gemini.")
            # Check the reference before making a provider request.
            validate_pair(request.context, "Short answer.")
            try:
                key, default = gemini_settings()
                model = request.model or default
                generation_start = time.perf_counter()
                with requests.Session() as remote:
                    answer = generate_answer(remote, key, model, request.context, request.question)
                generation_ms = round((time.perf_counter() - generation_start) * 1000, 2)
            except RuntimeError as error:
                raise HTTPException(502, str(error)) from error
            except requests.RequestException as error:
                raise HTTPException(502, "Could not reach Gemini. Check your connection and try again.") from error
            except (OSError, ValueError) as error:
                raise HTTPException(502, "Could not read Gemini settings or its response.") from error
            if answer.strip().rstrip(".") == "INSUFFICIENT_INFORMATION":
                return dict(verdict="ABSTAIN", answer="The reference does not provide enough information.",
                            generation_ms=generation_ms, latency_ms=None, model_mode=None,
                            gemini_model=model, total_ms=round((time.perf_counter() - start) * 1000, 2))
        if not answer:
            raise HTTPException(400, "Enter an answer to check.")
        validate_pair(request.context, answer)
        result = verify(request_class(context=request.context, response=answer)).model_dump()
        return {**result, "answer": answer, "generation_ms": generation_ms,
                "gemini_model": model, "total_ms": round((time.perf_counter() - start) * 1000, 2)}

    return router
