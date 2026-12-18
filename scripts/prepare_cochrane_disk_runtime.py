"""Build and memory-check lossless full-corpus runtime storage; no model/API calls."""
from pathlib import Path
import json
import signal
import sys
import threading

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.config import load_config
from study_matcher.disk_backed_corpus import build_corpus, DiskStudyVectorStore
from study_matcher.io import write_json
from index_cochrane_full import MemoryGuard


class StoredOnly:
    def embed_documents(self,*args):raise RuntimeError('Paid embeddings blocked')
    def embed_query(self,*args):raise RuntimeError('Paid embeddings blocked')


if __name__=='__main__':
    config=load_config(ROOT/'configs/matcher.cochrane-full.toml')
    directory=config.paths.work_dir/'cochrane_runtime_preflight'
    directory.mkdir(parents=True,exist_ok=True)
    stop=threading.Event()
    for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,lambda *_:stop.set())
    guard=MemoryGuard(directory,stop)
    try:
        guard.start()
        database=directory/'corpus.sqlite3'
        metadata=build_corpus(config.sample_dir,database,guard.check)
        guard.check()
        store=DiskStudyVectorStore(config,database,embedding_client=StoredOnly())
        guard.check()
        result={'status':'ready','metadata':metadata,'publications':len(store.publications),
                'studies':len(store.studies),'lexical_documents':len(store._evidence_index.documents),'model_calls':0}
        write_json(directory/'preparation.json',result)
        print(json.dumps(result,indent=2),flush=True)
        store.client.close()
    finally:guard.close()
