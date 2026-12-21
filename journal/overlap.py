"""Report exact token-span coverage. Never interpret this as a publisher score."""
import argparse
from pathlib import Path
import json
import re
import subprocess
import unicodedata


def tokens(path):
    if path.suffix.lower()=='.pdf':
        text = subprocess.check_output(['pdftotext','-raw',str(path),'-'],text=True)
        text = re.sub(r'(?<=\w)-\n(?=\w)','',text)
    else:
        text = path.read_text(encoding='utf-8')
    words = re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',text).casefold())
    if not words:
        raise ValueError(f'No extractable text in {path}')
    return words


def spans(old,new,k):
    index = {tuple(old[j:j+k]) for j in range(len(old)-k+1)}
    return {p for j in range(len(new)-k+1) if tuple(new[j:j+k]) in index
            for p in range(j,j+k)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new',type=Path)
    parser.add_argument('prior',type=Path,nargs='+')
    args=parser.parse_args()
    new=tokens(args.new)
    old={str(path):tokens(path) for path in args.prior}
    if min(map(len,[new,*old.values()]))<12:
        parser.error('At least 12 tokens per document are required')
    result={'new_tokens':len(new)}
    for k in [8,12]:
        matches={path:spans(words,new,k) for path,words in old.items()}
        matches['union']=set.union(*matches.values())
        result[f'exact_{k}_word_coverage_percent']={
            path:round(100*len(pos)/len(new),3) for path,pos in matches.items()}
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
