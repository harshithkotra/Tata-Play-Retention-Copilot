"""Configurable offline/live chat-completion client with bounded rate-limit retries."""
import os,time
import mock_llm
BASE_DELAY=.05
RECOVERED_429=0

def call_llm(messages,temperature=0.0,max_tokens=300,include_auth=True,url=None):
    """Call the offline mock by default, or an opt-in live endpoint; retry HTTP 429 only."""
    live=os.getenv('LLM_MODE','mock').lower()=='live'; endpoint=url or (os.getenv('LLM_URL',mock_llm.URL) if live else mock_llm.URL)
    headers={'Content-Type':'application/json'}
    key=os.getenv('LLM_API_KEY','')
    if include_auth and (not live or key): headers['Authorization']=f'Bearer {key or "offline-test-token"}'
    payload={'model':'openai/gpt-4o-mini','messages':messages,'temperature':temperature,'max_tokens':max_tokens}
    post=__import__('requests').post if live else mock_llm.post
    global RECOVERED_429
    for n in range(4):
        response=post(endpoint,headers=headers,json=payload,timeout=60) if live else post(endpoint,headers=headers,json=payload)
        if response.status_code==429 and n<3:
            RECOVERED_429 += 1
            time.sleep(BASE_DELAY*(2**n)); continue
        if response.status_code!=200: raise RuntimeError(f'LLM request failed with HTTP {response.status_code}: {response.text}')
        body=response.json(); choice=body['choices'][0]
        if choice.get('finish_reason')=='length': print('WARNING: model response truncated (finish_reason=length)')
        return choice['message']['content']
    raise RuntimeError('LLM request remained rate-limited after 3 retries')
