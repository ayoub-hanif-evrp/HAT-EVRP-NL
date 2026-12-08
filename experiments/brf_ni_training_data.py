"""Generate new development-only designs and independent exact-evaluation teachers."""

from argparse import ArgumentParser, Namespace
import json
from pathlib import Path

from experiments.v4_stage1 import FOUNDATION, PROTOCOL, ROOT, dataset, new, read, rows, write
from experiments.v4_teacher import solve_teacher
from rf_nco.v4_data import restore


LEARNING = ROOT/"configs/brf_ni_stage3.json"
NAMES = {"train":"brf_ni_train", "validation":"brf_ni_validation"}


def setup():
    c, protocol, foundation = read(LEARNING), read(PROTOCOL), read(FOUNDATION)
    for split, name in NAMES.items():
        protocol["splits"][name] = c[f"{split}_split"]
    return c, protocol, foundation


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("command",choices=("register","teacher"))
    arg.add_argument("--split",choices=NAMES,required=True)
    arg.add_argument("--manifest",type=Path)
    arg.add_argument("--output",type=Path,required=True)
    arg.add_argument("--shards",type=int,default=1)
    arg.add_argument("--shard",type=int,default=0)
    a = arg.parse_args()
    c, protocol, foundation = setup()
    a.output.mkdir(parents=True,exist_ok=False)
    if a.command == "register":
        result = dataset(Namespace(output=a.output,split=NAMES[a.split]),protocol,foundation)
        with new(a.output,"summary.json") as stream:
            json.dump(result,stream,indent=2)
            stream.write("\n")
        return
    with new(a.output,"teacher.jsonl") as stream:
        for index,row in enumerate(rows(a.manifest)):
            if index%a.shards != a.shard:
                continue
            if row["locked"] or row["split"] != NAMES[a.split]:
                raise ValueError("Unexpected training-data registration")
            if row["status"] != "WITNESSED":
                write(stream,dict(id=row["id"],status="UNWITNESSED"))
                continue
            i=restore(row,protocol,foundation)
            result=solve_teacher(i,row,c)
            write(stream,result)
            stream.flush()


if __name__ == "__main__":
    main()
