"""Local, resumable PDF integrity and conservative title-correspondence screening; no OCR/models."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib,json,re,subprocess,sys,unicodedata
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.io import read_json,read_jsonl,sha256_file,write_json
from study_matcher.pdf_mapping import load_pdf_mapping
POPPLER=Path('/Users/kei/.local/share/thesis-tools/bin')
STOP=set('a an and as at by for from in is of on or the to with study trial treatment patients clinical effects effect randomized randomised controlled'.split())
def tokens(text):
 text=unicodedata.normalize('NFKC',str(text)).casefold()
 words=set(re.findall(r'[a-z0-9]{3,}',text))-STOP
 han=''.join(re.findall(r'[\u3400-\u9fff]',text))
 return words|{han[i:i+2] for i in range(len(han)-1)}
def inspect(row,pubs,store):
 rid=row['report_id']; p=store/f'{rid}.pdf'
 result={'report_id':rid,'publication_id':row['publication_id'],'dataset_titles':sorted({str(x.get('title','')) for x in pubs}), 'mapping_status':row['status']}
 if row['status']=='missing':return {**result,'identity_status':'no_file'}
 try:
  digest=sha256_file(p)
  result['sha256_matches']=digest==row.get('sha256')
  if not result['sha256_matches']:return {**result,'identity_status':'integrity_mismatch'}
  if row['status']!='available':return {**result,'identity_status':'invalid_pdf_header'}
  output=subprocess.run([str(POPPLER/'pdftotext'),'-f','1','-l','2','-enc','UTF-8',str(p),'-'],capture_output=True,timeout=8)
  text=output.stdout.decode('utf-8',errors='replace')
  result.update(text_chars=len(text.strip()),extract_returncode=output.returncode)
  if output.returncode!=0:return {**result,'identity_status':'extraction_error'}
  evidence=tokens(text[:16000]); scores=[]
  for title in result['dataset_titles']:
   expected=tokens(title); scores.append({'title':title,'distinct_title_tokens':len(expected),'matched_title_tokens':len(expected&evidence),'title_token_coverage':len(expected&evidence)/len(expected) if expected else 0})
  best=max(scores,key=lambda s:s['title_token_coverage'])
  result.update(best_title_match=best,text_excerpt=text[:2200])
  if best['distinct_title_tokens']>=4 and best['title_token_coverage']>=.8:
   status='title_supported'
  elif len(text.strip())<150:status='insufficient_native_text'
  else:status='identity_review_needed'
  return {**result,'identity_status':status}
 except subprocess.TimeoutExpired:return {**result,'identity_status':'extraction_timeout'}
 except OSError as e:return {**result,'identity_status':'io_error','error_type':type(e).__name__}
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--limit',type=int);args=ap.parse_args()
 mapping=ROOT/'.cache/study_matcher/pdf_mappings/alessandro-local-pdfs-v1'
 manifest, rows=load_pdf_mapping(mapping); store=Path(manifest['pdf_store'])
 source=ROOT/'.cache/alessandro_data/studies_dataset.json'
 if sha256_file(source)!=manifest['source_sha256']:raise ValueError('Source dataset changed')
 pubs=defaultdict(list)
 for study in read_json(source):
  for p in study['publications']:pubs[str(p['report_id'])].append(p)
 out=ROOT/'.cache/study_matcher/development_checks/pdf-identity-20261022';out.mkdir(parents=True,exist_ok=True)
 context={'mapping_manifest_sha256':sha256_file(mapping/'manifest.json'),'source_sha256':sha256_file(source),'script_sha256':sha256_file(Path(__file__)),'scope':'SHA-256 all files; first two pages native text only. Conservative title support is not adjudicated identity; ambiguous/scanned/non-English files require review.'}
 if (out/'context.json').exists() and read_json(out/'context.json')!=context:raise ValueError('Audit inputs/code changed; preserve prior audit and use a new output version')
 write_json(out/'context.json',context)
 journal=out/'records.jsonl'; existing={r['report_id']:r for r in read_jsonl(journal)} if journal.exists() else {}
 todo=[r for r in rows.values() if r['report_id'] not in existing]
 if args.limit:todo=todo[:args.limit]
 with ThreadPoolExecutor(max_workers=4) as pool,journal.open('a') as stream:
  futures=[pool.submit(inspect,r,pubs[r['report_id']],store) for r in todo]
  for i,future in enumerate(as_completed(futures),1):
   r=future.result();existing[r['report_id']]=r;stream.write(json.dumps(r,ensure_ascii=False)+'\n');stream.flush()
   if i%1000==0:print('Audited',len(existing),'/',len(rows),flush=True)
 summary={**context,'records':len(existing),'expected':len(rows),'complete':len(existing)==len(rows),'statuses':dict(Counter(r['identity_status'] for r in existing.values()))}
 write_json(out/'summary.json',summary);print(summary,flush=True)
if __name__=='__main__':main()
