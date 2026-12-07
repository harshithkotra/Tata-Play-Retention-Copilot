
"""Offline ticket classification, validated extraction, Chroma retrieval and retention briefs."""

from pathlib import Path
from typing import Literal, Optional
import json
import re
import sqlite3

import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
import mock_llm
import llm_client
from llm_client import call_llm
from features import build_features, FEATURES
import joblib
import numpy as np


ROOT = Path(__file__).parent
RAW = ROOT / 'data/raw'
POL = ROOT / 'data/policies'
OUT = ROOT / 'outputs'
FALLBACK = "I don't have enough information to answer that."


class TicketRecord(BaseModel):
    """Validated ticket extraction schema."""
    subscriber_id: Optional[str] = None
    category: Literal['billing', 'signal', 'plan_change', 'cancellation', 'other']
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


class RetentionBrief(BaseModel):
    """Validated subscriber retention brief schema."""
    subscriber_id: str
    risk_band: Literal['High', 'Medium', 'Low']
    recommended_action: str
    policy_source: str


def lc_messages(pv):
    """Convert LangChain messages to mock chat-completion format."""
    role = {'system': 'system', 'human': 'user', 'ai': 'assistant'}
    return [
        {'role': role[m.type], 'content': m.content}
        for m in pv.to_messages()
    ]


def invoke_llm(pv):
    """Invoke configured LLM client."""
    return call_llm(lc_messages(pv))


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks."""
    step = size - overlap
    return [
        text[i:i + size]
        for i in range(0, len(text), step)
        if len(text[i:i + size]) > 0
    ]


def policy_chunks(size=400, overlap=60):
    """Load policy documents and return chunks with metadata."""
    out = []

    for p in sorted(POL.glob('*.txt')):
        for i, c in enumerate(chunk_text(p.read_text(), size, overlap)):
            out.append({
                'id': f'{p.name}:{i}',
                'source': p.name,
                'chunk': i,
                'text': c
            })

    return out


def make_collection(chunks):
    """Create or recreate an in-memory cosine Chroma collection."""
    client = chromadb.Client()
    ef = embedding_functions.ONNXMiniLM_L6_V2()

    # FIX: Delete an existing collection before creating it.
    try:
        client.delete_collection(name='policy_docs')
    except Exception:
        pass

    col = client.create_collection(
        name='policy_docs',
        embedding_function=ef,
        metadata={'hnsw:space': 'cosine'}
    )

    if chunks:
        col.add(
            ids=[x['id'] for x in chunks],
            documents=[x['text'] for x in chunks],
            metadatas=[
                {'source': x['source'], 'chunk': x['chunk']}
                for x in chunks
            ]
        )

    return client, col


def retrieve(col, query, k=3):
    """Retrieve top-k policy chunks."""
    r = col.query(query_texts=[query], n_results=min(k, col.count()))

    return [
        {
            'source': m['source'],
            'chunk': m['chunk'],
            'similarity': 1 - float(d),
            'text': t
        }
        for m, d, t in zip(
            r['metadatas'][0],
            r['distances'][0],
            r['documents'][0]
        )
    ]


def answer(col, question, threshold=0.32, grounded=True):
    """Generate answers using retrieved policy context."""
    hits = retrieve(col, question, 3)

    if not hits:
        return FALLBACK, []

    if grounded and hits[0]['similarity'] < threshold:
        return FALLBACK, [h['source'] for h in hits]

    context = '\n\n'.join(
        f"[{h['source']}]\n{h['text']}" for h in hits
    )

    sys = (
        'POLICY ASSISTANT. Answer using only the context below. '
        'If the context does not contain the answer, say you do not '
        'have enough information to answer.'
        if grounded else
        'POLICY ASSISTANT. Answer the question.'
    )

    user = f'CONTEXT:\n{context}\nQUESTION:\n{question}'

    response = call_llm([
        {'role': 'system', 'content': sys},
        {'role': 'user', 'content': user}
    ])

    return response, [h['source'] for h in hits]


def classify_tickets():
    """Run weak, zero-shot and few-shot ticket classifiers."""
    tickets = pd.read_csv(RAW / 'tickets.csv')
    readable = tickets[tickets.text.ne('...')].copy()
    examples = pd.read_csv(RAW / 'few_shot_examples.csv')

    base = (
        'You are a support-ticket classifier. Choose exactly one label '
        'from billing, signal, plan_change, cancellation. '
        'Respond with only the label. Do not create new labels.'
    )

    def run(system):
        llm_client.RECOVERED_429 = 0
        prompt = ChatPromptTemplate.from_messages([
            ('system', system),
            ('human', '{ticket}')
        ])

        chain = prompt | invoke_llm | StrOutputParser()
        mock_llm.reset()

        values = [
            chain.invoke({'ticket': t})
            for t in readable.text
        ]

        print('recovered_429', llm_client.RECOVERED_429)
        return values

    weak = run('TICKET CLASSIFIER. Classify the ticket.')
    zero = run('TICKET CLASSIFIER. ' + base)

    fs = 'TICKET CLASSIFIER. ' + base + '\n'
    fs += '\n'.join(
        f'Ticket: {x.text}\nLabel: {x.label}'
        for x in examples.itertuples()
    )

    few = run(fs)

    pd.DataFrame({
        'ticket_id': readable.ticket_id,
        'true_category': readable.true_category,
        'zero_shot': zero,
        'few_shot': few
    }).to_csv(OUT / 'ticket_classification.csv', index=False)

    for name, vals in [
        ('weak', weak),
        ('zero', zero),
        ('few', few)
    ]:
        print(
            'classifier',
            name,
            'valid',
            sum(x in mock_llm.LABELS for x in vals),
            'correct',
            sum(a == b for a, b in zip(vals, readable.true_category))
        )


def extract_tickets():
    """Extract ticket information using Pydantic validation and retries."""
    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages([
        (
            'system',
            'TICKET EXTRACTOR. Extract the ticket fields.\n'
            '{format_instructions}'
        ),
        ('human', '{ticket}')
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    tickets = pd.read_csv(RAW / 'tickets.csv')
    mock_llm.reset()
    llm_client.RECOVERED_429 = 0
    rows = []

    for row in tickets.itertuples():
        record = None
        attempts = 0
        status = 'manual_review'
        first_error = ''

        try:
            pv = prompt.invoke({'ticket': row.text})
            messages = lc_messages(pv)

            for attempt in range(3):
                attempts += 1
                bad = call_llm(messages)

                try:
                    record = parser.parse(bad)
                    status = (
                        'valid_first'
                        if attempt == 0
                        else 'valid_after_retry'
                    )
                    break

                except Exception as e:
                    if attempt == 0:
                        first_error = str(e)

                    if attempt == 2:
                        break

                    messages += [
                        {'role': 'assistant', 'content': bad},
                        {
                            'role': 'user',
                            'content': 'VALIDATION ERROR: ' + str(e)
                        }
                    ]

        except Exception:
            pass

        rows.append({
            'ticket_id': row.ticket_id,
            'status': status,
            'attempts': attempts,
            'first_error': first_error,
            'record': record.model_dump() if record else None
        })

    with (OUT / 'ticket_extractions.jsonl').open('w') as f:
        for x in rows:
            f.write(json.dumps(x) + '\n')

    print(
        'extraction',
        pd.Series([x['status'] for x in rows]).value_counts().to_dict(),
        'recovered_429',
        llm_client.RECOVERED_429
    )


def keyword_top1(question):
    """Return policy with the most shared non-stop words."""
    words = set(re.findall(r'[a-z]+', question.lower())) - mock_llm.STOP
    scores = []

    for p in sorted(POL.glob('*.txt')):
        pw = set(
            re.findall(r'[a-z]+', p.read_text().lower())
        ) - mock_llm.STOP

        scores.append((len(words & pw), p.name))

    return sorted(scores, key=lambda x: (-x[0], x[1]))[0][1]


def eval_rag():
    """Evaluate semantic retrieval and grounded answers."""
    docs = policy_chunks()

    print(
        'chunks',
        len(docs),
        pd.Series([x['source'] for x in docs]).value_counts().to_dict()
    )

    _, col = make_collection(docs)

    ev = pd.read_csv(RAW / 'policy_eval.csv').fillna('')
    rows = []
    sims_ans = []
    sims_un = []
    keyword_correct = 0

    for q in ev.itertuples():
        hits = retrieve(col, q.question, 3)
        top = hits[0]

        hit = any(
            h['source'] == q.expected_file
            for h in hits
        )

        if q.expected_file:
            sims_ans.append(top['similarity'])
            keyword_correct += (
                keyword_top1(q.question) == q.expected_file
            )
        else:
            sims_un.append(top['similarity'])

        ga, _ = answer(col, q.question, 0.32, True)
        ua, _ = answer(col, q.question, 0.32, False)

        rows.append({
            'question': q.question,
            'expected_file': q.expected_file,
            'top1_source': top['source'],
            'top1_similarity': top['similarity'],
            'hit_at_3': hit,
            'grounded_answer': ga,
            'ungrounded_answer': ua
        })

    pd.DataFrame(rows).to_csv(
        OUT / 'rag_eval.csv',
        index=False
    )

    print(
        'rag answerable top1/top3',
        sum(
            x['top1_source'] == x['expected_file']
            for x in rows if x['expected_file']
        ),
        sum(
            x['hit_at_3']
            for x in rows if x['expected_file']
        ),
        'sim ranges',
        min(sims_ans),
        max(sims_ans),
        min(sims_un),
        max(sims_un),
        'keyword',
        keyword_correct
    )

    small = policy_chunks(200, 30)
    _, smallcol = make_collection(small)

    hits_facts = 0
    answers_facts = 0

    for q in ev[ev.expected_file.ne('')].itertuples():
        hs = retrieve(smallcol, q.question, 3)

        hits_facts += any(
            q.expected_fact.lower() in h['text'].lower()
            for h in hs
        )

        a, _ = answer(smallcol, q.question, 0.0, True)

        answers_facts += (
            q.expected_fact.lower() in a.lower()
        )

    print(
        'small chunks',
        len(small),
        'facts in top3',
        hits_facts,
        'grounded fact answers',
        answers_facts
    )


def retention_briefs():
    """Create policy-grounded retention briefs for top 15 subscribers."""
    scores = pd.read_csv(OUT / 'retention_priority.csv')
    seg = pd.read_csv(OUT / 'segments.csv')

    saved = joblib.load(OUT / 'churn_model.joblib')
    model = saved['pipeline']

    subs = pd.read_csv(ROOT / 'data/clean/subscribers.csv')
    recharges = pd.read_csv(ROOT / 'data/clean/recharges.csv')

    feat = build_features(subs, recharges)
    feat = feat.set_index('subscriber_id')

    _, col = make_collection(policy_chunks())
    results = []

    with sqlite3.connect(ROOT / 'data/tataplay.db') as con:
        for row in scores.itertuples():

            sql = pd.read_sql_query(
                """
                SELECT
                    s.tenure_months,
                    COALESCE(
                        SUM(
                            CASE
                                WHEN LOWER(r.status)='failed'
                                THEN 1 ELSE 0
                            END
                        ), 0
                    ) AS n_failed_6m
                FROM subscribers s
                LEFT JOIN recharges r
                    ON s.subscriber_id=r.subscriber_id
                    AND r.recharge_date <= '2026-03-31'
                WHERE s.subscriber_id=?
                GROUP BY s.subscriber_id
                """,
                con,
                params=[row.subscriber_id]
            ).iloc[0]

            X = feat.loc[[row.subscriber_id], FEATURES].replace(
                {None: np.nan}
            )

            prob = float(model.predict_proba(X)[0, 1])

            assert round(prob, 4) == round(
                float(row.churn_probability), 4
            )

            band = (
                'High' if prob >= 0.4
                else 'Medium' if prob >= 0.2
                else 'Low'
            )

            segment = seg.loc[
                seg.subscriber_id.eq(row.subscriber_id),
                'segment_name'
            ].iloc[0]

            ten = int(sql.tenure_months)
            nf = int(sql.n_failed_6m)

            hits = retrieve(
                col,
                f'retention offer for a {band} risk subscriber '
                f'with {ten} months tenure and {nf} failed recharges',
                3
            )

            ctx = '\n\n'.join(
                f"[{h['source']}]\n{h['text']}"
                for h in hits
            )

            user = (
                f'FACTS:\n'
                f'subscriber_id: {row.subscriber_id}\n'
                f'risk_band: {band}\n'
                f'tenure_months: {ten}\n'
                f'failed_recharges_6m: {nf}\n'
                f'segment: {segment}\n\n'
                f'POLICY CONTEXT:\n{ctx}'
            )

            parser = PydanticOutputParser(
                pydantic_object=RetentionBrief
            )

            msgs = [
                {
                    'role': 'system',
                    'content': (
                        'RETENTION BRIEF. Reply with one JSON object '
                        'only and use only the policy context.'
                    )
                },
                {'role': 'user', 'content': user}
            ]

            brief = None

            for attempt in range(3):
                raw = call_llm(msgs)

                try:
                    brief = parser.parse(raw)

                    assert brief.subscriber_id == row.subscriber_id
                    assert brief.risk_band == band
                    assert brief.policy_source in {
                        p.name for p in POL.glob('*.txt')
                    }

                    break

                except Exception as e:
                    msgs += [
                        {'role': 'assistant', 'content': raw},
                        {
                            'role': 'user',
                            'content': 'VALIDATION ERROR: ' + str(e)
                        }
                    ]

            results.append({
                'subscriber_id': row.subscriber_id,
                'churn_probability': prob,
                'risk_band': band,
                'tenure_months': ten,
                'failed_recharges_6m': nf,
                'segment': segment,
                'brief': brief.model_dump() if brief else None
            })

    with (OUT / 'retention_briefs.jsonl').open('w') as f:
        for x in results:
            f.write(json.dumps(x) + '\n')

    valid = [
        x for x in results if x['brief']
    ]

    print(
        'briefs',
        len(valid),
        'bands',
        pd.Series([
            x['risk_band'] for x in results
        ]).value_counts().to_dict(),
        'actions',
        pd.Series([
            x['brief']['recommended_action']
            for x in valid
        ]).value_counts().to_dict()
    )


def pydantic_demo():
    """Demonstrate Pydantic validation."""
    ok = TicketRecord.model_validate({
        'subscriber_id': 'TP00001',
        'category': 'billing',
        'urgency': '3',
        'wants_refund': False
    })

    print(
        'pydantic string urgency ->',
        ok.urgency,
        type(ok.urgency).__name__
    )

    for bad in [
        {
            'subscriber_id': None,
            'category': 'billing',
            'urgency': 9,
            'wants_refund': False
        },
        {
            'subscriber_id': None,
            'category': 'refund',
            'urgency': 3,
            'wants_refund': False
        }
    ]:
        try:
            TicketRecord.model_validate(bad)
        except ValidationError as exc:
            print(
                'pydantic validation errors',
                [
                    (e['loc'], e['type'])
                    for e in exc.errors()
                ]
            )


def client_demo():
    """Exercise mock HTTP errors, memory and rate-limit recovery."""
    mock_llm.reset()

    print(
        'client 401',
        mock_llm.post(
            mock_llm.URL,
            headers={},
            json={
                'model': 'x',
                'messages': [
                    {'role': 'user', 'content': 'hi'}
                ]
            }
        ).status_code
    )

    mock_llm.reset()

    print(
        'client 404',
        mock_llm.post(
            'https://wrong.invalid',
            headers={'Authorization': 'Bearer x'},
            json={
                'model': 'x',
                'messages': [
                    {'role': 'user', 'content': 'hi'}
                ]
            }
        ).status_code
    )

    mock_llm.reset()

    print(
        'length demo',
        call_llm(
            [{'role': 'user', 'content': 'Say hello in a complete sentence.'}],
            max_tokens=3
        )
    )

    mock_llm.reset()

    print(
        'memory absent',
        call_llm([
            {'role': 'user', 'content': 'What is my name?'}
        ])
    )

    mock_llm.reset()

    print(
        'memory supplied',
        call_llm([
            {'role': 'user', 'content': 'My name is Asha.'},
            {'role': 'assistant', 'content': 'Nice to meet you.'},
            {'role': 'user', 'content': 'What is my name?'}
        ])
    )

    mock_llm.reset()
    llm_client.RECOVERED_429 = 0

    for _ in range(30):
        call_llm([
            {'role': 'user', 'content': 'Hello.'}
        ])

    print(
        'rate-limit demo recovered',
        llm_client.RECOVERED_429,
        'post calls',
        mock_llm._state['calls']
    )


def main():
    """Run all Part D pipelines in dependency order."""
    client_demo()
    pydantic_demo()
    classify_tickets()
    extract_tickets()
    eval_rag()
    retention_briefs()


if __name__ == '__main__':
    main()
