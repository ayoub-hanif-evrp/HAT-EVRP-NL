"""Verify source snapshot hashes and package the full library outside scratch."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import gzip
import json

from experiments.rl_v3_experience import ARCHIVE, OUT, SPEC


def archive():
    destination = Path('archive/hat_rl_v3_snapshots.zip')
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging = destination.with_suffix('.pending')
    manifest = {}
    with ZipFile(staging,'w',compression=ZIP_STORED) as bundle:
        for n in range(SPEC['instances']):
            case = json.loads(gzip.decompress((OUT/f'case-{n:02}.json.gz').read_bytes()))
            for s in case['states']:
                path = ARCHIVE/f"{n:02}-{s['stage']}.pkl.gz"
                packed = path.read_bytes()
                if sha256(gzip.decompress(packed)).hexdigest()!=s['sha256']:
                    raise ValueError('Source snapshot checksum mismatch')
                bundle.writestr(path.name,packed)
                manifest[path.name]=s['sha256']
    staging.replace(destination)
    with destination.open('rb') as stream:
        digest=sha256()
        for block in iter(lambda:stream.read(2**20),b''):
            digest.update(block)
    receipt=dict(path=str(destination),bytes=destination.stat().st_size,sha256=digest.hexdigest(),
                 cloudpickle_version='3.1.2',members=manifest)
    (OUT/'archive.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    archive()
