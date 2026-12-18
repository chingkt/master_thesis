"""Exact profile storage and existing retrieval semantics with bounded RAM.

This changes storage, not tokenization, BM25, identifier rules, ranking, evidence,
or the Qdrant collection. SQLite postings are presented to PublicationEvidenceIndex
in the same sorted publication order as its in-memory constructor.
"""
from collections import Counter, OrderedDict
from collections.abc import Mapping
import json
from pathlib import Path
import sqlite3
import threading

from . import retrieval
from .io import canonical_json, read_jsonl, sha256_file
from .retrieval import LexicalDocument, PublicationEvidenceIndex, lexical_tokens, publication_identifiers, _lexical_fields
from .vector_store import StudyVectorStore

SCHEMA = 'disk-backed-exact-corpus-v1'


def build_corpus(sample_dir: Path, destination: Path, check=lambda: None):
    """Atomically derive full evidence and exact postings; never embed or query LLMs."""
    identity = {'schema': SCHEMA, 'retrieval_sha256': sha256_file(Path(retrieval.__file__)),
                'implementation_sha256': sha256_file(Path(__file__)),
                'sources': {n: sha256_file(sample_dir/n) for n in
                            ['publication_profiles.jsonl', 'study_profiles.jsonl']}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        with sqlite3.connect(f'file:{destination}?mode=ro', uri=True) as cx:
            metadata = json.loads(cx.execute('SELECT value FROM metadata').fetchone()[0])
            if metadata['identity'] != identity:
                raise ValueError('Disk corpus source/implementation identity changed')
        return metadata
    temp = destination.with_suffix('.building.sqlite3')
    temp.unlink(missing_ok=True)
    cx = sqlite3.connect(temp)
    try:
        cx.executescript('''PRAGMA synchronous=FULL;
            PRAGMA cache_size=-16384;
            PRAGMA temp_store=FILE;
            CREATE TABLE publications (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE studies (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE owners (publication_id TEXT PRIMARY KEY, study_id TEXT NOT NULL);
            CREATE TABLE documents (id TEXT PRIMARY KEY, study_id TEXT, publication_type TEXT, length INTEGER);
            CREATE TABLE postings (term TEXT, publication_id TEXT, frequency INTEGER,
                                   PRIMARY KEY(term,publication_id)) WITHOUT ROWID;
            CREATE TABLE identifiers (kind TEXT, value TEXT, publication_id TEXT,
                                      PRIMARY KEY(kind,value,publication_id)) WITHOUT ROWID;
            CREATE TABLE metadata (value TEXT NOT NULL);''')
        studies = publications = total_length = 0
        for study in read_jsonl(sample_dir/'study_profiles.jsonl'):
            check()
            sid = str(study['study_id'])
            cx.execute('INSERT INTO studies VALUES (?,?)', (sid, canonical_json(study)))
            for pid in set(map(str, study.get('publication_ids') or [])):
                cx.execute('INSERT INTO owners VALUES (?,?)', (pid, sid))
            studies += 1
            if studies % 1000 == 0: cx.commit()
        cx.commit()
        for profile in read_jsonl(sample_dir/'publication_profiles.jsonl'):
            check()
            pid = str(profile['publication_id'])
            owner = cx.execute('SELECT study_id FROM owners WHERE publication_id=?', (pid,)).fetchone()
            if owner is None: raise ValueError('Publication without a source study')
            cx.execute('INSERT INTO publications VALUES (?,?)', (pid, canonical_json(profile)))
            freq = Counter(t for field in _lexical_fields(profile) for t in lexical_tokens(field))
            length = sum(freq.values()); total_length += length
            cx.execute('INSERT INTO documents VALUES (?,?,?,?)',
                       (pid, owner[0], str(profile.get('publication_type') or 'unknown'), length))
            cx.executemany('INSERT INTO postings VALUES (?,?,?)', ((t, pid, f) for t,f in freq.items()))
            cx.executemany('INSERT INTO identifiers VALUES (?,?,?)',
                           ((kind,value,pid) for kind,value in publication_identifiers(profile)))
            publications += 1
            if publications % 1000 == 0:
                cx.commit()
                print(f'Disk corpus: {publications} publication profiles and exact postings persisted', flush=True)
        metadata = {'identity': identity, 'publications': publications, 'studies': studies,
                    'average_length': total_length/publications if publications else 1.0}
        cx.execute('INSERT INTO metadata VALUES (?)', (canonical_json(metadata),))
        cx.commit();cx.close();temp.replace(destination)
        return metadata
    finally:
        cx.close()


class Connections:
    def __init__(self, path):
        self.path = path
        self.local = threading.local()

    def get(self):
        if not hasattr(self.local, 'cx'):
            self.local.cx = sqlite3.connect(f'file:{self.path}?mode=ro', uri=True)
            self.local.cx.execute('PRAGMA cache_size=-8192')
            self.local.cx.execute('PRAGMA query_only=ON')
        return self.local.cx


class ProfileMapping(Mapping):
    """LRU-bounded JSON objects; changing a returned object never rewrites source."""
    def __init__(self, connections, table, cache_size=32):
        if table not in {'publications', 'studies'}:raise ValueError('Invalid profile table')
        self.connections,self.table,self.cache_size = connections,table,cache_size
        self.local = threading.local()
        self.count = connections.get().execute(f'SELECT count(*) FROM {table}').fetchone()[0]

    def __len__(self):return self.count

    def __iter__(self):
        return (r[0] for r in self.connections.get().execute(f'SELECT id FROM {self.table} ORDER BY rowid'))

    def __getitem__(self, key):
        if not hasattr(self.local,'cache'):self.local.cache = OrderedDict()
        cache = self.local.cache
        if key in cache:
            cache.move_to_end(key);return cache[key]
        row = self.connections.get().execute(f'SELECT payload FROM {self.table} WHERE id=?', (key,)).fetchone()
        if row is None:raise KeyError(key)
        value = json.loads(row[0]);cache[key] = value
        if len(cache)>self.cache_size:cache.popitem(last=False)
        return value


class Postings:
    def __init__(self, connections):self.connections = connections

    def get(self, term, default=None):
        rows = self.connections.get().execute(
            'SELECT publication_id,frequency FROM postings WHERE term=? ORDER BY publication_id', (term,))
        return dict(rows)


class Identifiers:
    def __init__(self, connections):self.connections = connections

    def get(self, key, default=None):
        return {r[0] for r in self.connections.get().execute(
            'SELECT publication_id FROM identifiers WHERE kind=? AND value=?', key)}


class DiskEvidenceIndex(PublicationEvidenceIndex):
    """Inherits the original search algorithms without replacing their arithmetic."""
    def __init__(self, connections):
        cx = connections.get()
        metadata = json.loads(cx.execute('SELECT value FROM metadata').fetchone()[0])
        self.average_length = metadata['average_length']
        self.documents = {pid: LexicalDocument(pid,sid,kind,length,Counter())
                          for pid,sid,kind,length in cx.execute('SELECT * FROM documents ORDER BY id')}
        self.postings = Postings(connections)
        self.identifier_publications = Identifiers(connections)


class DiskStudyVectorStore(StudyVectorStore):
    def __init__(self, config, database, *, embedding_client, qdrant_client=None):
        super().__init__(config, embedding_client=embedding_client, qdrant_client=qdrant_client)
        self.connections = Connections(database)
        self.publications = ProfileMapping(self.connections, 'publications')
        self.studies = ProfileMapping(self.connections, 'studies')
        self._evidence_index = DiskEvidenceIndex(self.connections)

    def configure_profiles(self, publication_by_id, study_by_id):
        if publication_by_id is not self.publications or study_by_id is not self.studies:
            raise ValueError('Disk-backed retrieval must use its exact full source mappings')
