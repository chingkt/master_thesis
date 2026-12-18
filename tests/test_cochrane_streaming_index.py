"""Offline billing/recovery checks: no network requests or paid embeddings."""
from pathlib import Path
import importlib.util
import json
import threading
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('cochrane_streaming_index',ROOT/'scripts/index_cochrane_full.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Encoding:
    def encode(self,text):return list(text)


def test_batches_preserve_order_and_limits():
    texts=['aaa','bbbb','cc','d']
    batches=list(m.bounded_batches(texts,Encoding(),max_items=2,max_tokens=6))
    assert [t for part,n in batches for t in part]==texts
    assert all(len(part)<=2 and n<=6 for part,n in batches)
    with pytest.raises(ValueError):list(m.bounded_batches(['a'*8193],Encoding()))


def cache(tmp_path):
    return m.EmbeddingCache(tmp_path/'cache.sqlite3',provider='openai',model='text-embedding-3-small',dimensions=2)


def test_cap_blocks_before_http(tmp_path,monkeypatch):
    class NoHTTP:
        def post(self,*a,**k):pytest.fail('Spending limit must be checked before HTTP')
    ledger=m.PaidLedger(tmp_path/'job',cap=.001,rate=1)
    with cache(tmp_path) as c:
        with pytest.raises(m.Paused,match='spending guard'):ledger.embed(c,'general',['abc'],3,NoHTTP())
    assert ledger.summary()['requests_by_status']=={}
    ledger.cx.close()


def test_response_recovery_persists_vectors_and_does_not_rebill(tmp_path):
    ledger=m.PaidLedger(tmp_path/'job',cap=6,rate=2e-8)
    with cache(tmp_path) as c:
        rid=ledger.reserve('general',['first','second'],20,c)
        response={'data':[{'index':1,'embedding':[.3,.4]},{'index':0,'embedding':[.1,.2]}],
                  'usage':{'prompt_tokens':20,'cost':.0000004},'model':'openai/text-embedding-3-small'}
        m.atomic_gzip(tmp_path/'job/responses'/(rid+'.json.gz'),json.dumps(response).encode())
        ledger.recover(c)
        assert c.get('general','first')==pytest.approx([.1,.2])
        assert c.get('general','second')==pytest.approx([.3,.4])
        assert m.cache_has(c,'general','first')
        assert not m.cache_has(c,'participants','first')
        before=ledger.summary()
        ledger.recover(c)
        assert ledger.summary()==before
        assert before['newly_embedded_unique_vectors']==2
        assert before['cost_guard_accounted_usd']==pytest.approx(.0000004)
        assert not (tmp_path/'job/responses'/(rid+'.json.gz')).exists()
    ledger.cx.close()


def test_uncertain_request_never_automatically_reissued(tmp_path):
    ledger=m.PaidLedger(tmp_path/'job',6,2e-8)
    with cache(tmp_path) as c:
        ledger.reserve('general',['unconfirmed'],10,c)
        with pytest.raises(m.Paused,match='Not automatically reissued'):ledger.recover(c)
        assert not m.cache_has(c,'general','unconfirmed')
    ledger.cx.close()


def test_bad_response_retained_for_reconciliation(tmp_path):
    ledger=m.PaidLedger(tmp_path/'job',6,2e-8)
    with cache(tmp_path) as c:
        rid=ledger.reserve('general',['bad'],5,c)
        path=tmp_path/'job/responses'/(rid+'.json.gz')
        m.atomic_gzip(path,json.dumps({'data':[{'index':0,'embedding':[.1]}]}).encode())
        with pytest.raises(ValueError,match='dimension'):ledger.recover(c)
        assert path.exists()
        assert ledger.summary()['requests_by_status']=={'reserved':1}
    ledger.cx.close()


def test_pause_signal_and_resource_guard(tmp_path):
    stop=threading.Event();guard=m.MemoryGuard(tmp_path,stop)
    guard.check()
    guard.reason='VM available memory below 384 MiB'
    with pytest.raises(m.Paused,match='memory'):guard.check()
    guard.reason=None;stop.set()
    with pytest.raises(m.Paused,match='Graceful pause'):guard.check()
