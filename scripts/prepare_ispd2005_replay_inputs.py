"""Prepare the ISPD2005 macro-only inputs used by the replay experiments."""
import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import pickle
import tarfile

SOURCE = "https://www.ispd.cc/contests/05/ispd05-contest"
DATASETS = ("adaptec3", "adaptec4", "bigblue1", "bigblue2", "bigblue3", "bigblue4")
EAPLACE = {"bigblue2", "bigblue4"}


def prepare(dataset, archive, books, ea):
    directory = (ea / "benchmark" if dataset in EAPLACE else books) / dataset
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "prepared.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    listing = None
    if dataset in EAPLACE:
        with (ea / "node_list" / f"node_list_{dataset}_1024.pkl").open("rb") as stream:
            listing = set(pickle.load(stream))
    with tarfile.open(archive, "r:gz") as source:
        members = {Path(m.name).name: m for m in source.getmembers() if m.isfile()}

        def lines(suffix):
            name = f"{dataset}.{suffix}"
            if name not in members:
                name += ".gz"
            with ExitStack() as stack:
                stream = stack.enter_context(source.extractfile(members[name]))
                if name.endswith(".gz"):
                    stream = stack.enter_context(gzip.GzipFile(fileobj=stream))
                for line in stream:
                    fields = line.decode("ascii", errors="replace").split()
                    if fields:
                        yield fields

        nodes = {}
        for row in lines("nodes"):
            if len(row) < 3 or not row[0].startswith("o"):
                continue
            name = row[0]
            terminal = len(row) == 4 and row[-1] == "terminal"
            if (name in listing if listing is not None else terminal):
                nodes[name] = (int(row[1]), int(row[2]))
        if listing is not None:
            missing = {name for name in listing if name.startswith("o")} - nodes.keys()
            if missing:
                raise ValueError(f"EAPlace selected {len(missing)} macros missing in {dataset}")
        if not nodes:
            raise ValueError(f"No macro definitions in {dataset}")
        suffix = ".nodes" if listing is not None else "_512.nodes"
        with (directory / f"{dataset}{suffix}").open("w") as out:
            out.write(f"UCLA nodes 1.0\nNumNodes : {len(nodes)}\nNumTerminals : {len(nodes)}\n")
            for name, (w, h) in nodes.items():
                out.write(f"\t{name}\t{w}\t{h}\tterminal\n")

        positions = {}
        for row in lines("pl"):
            if row[0] in nodes:
                assert row[4] == "N", (dataset, row)
                positions[row[0]] = (row[1], row[2])
        if positions.keys() != nodes.keys():
            raise ValueError(f"Missing macro coordinates in {dataset}")
        with (directory / f"{dataset}.pl").open("w") as out:
            out.write("UCLA pl 1.0\n")
            for name, (x, y) in positions.items():
                out.write(f"{name} {x} {y} : N\n")

        nets = []
        pins = {}
        for row in lines("nets"):
            if row[0] == "NetDegree":
                if len(pins) > 1:
                    nets.append(pins)
                pins = {}
            elif row[0] in nodes and row[0] not in pins:
                pins[row[0]] = (row[-2], row[-1])
        if len(pins) > 1:
            nets.append(pins)
        if not nets:
            raise ValueError(f"No retained macro nets in {dataset}")
        with (directory / f"{dataset}.nets").open("w") as out:
            out.write(f"UCLA nets 1.0\nNumNets : {len(nets)}\nNumPins : {sum(map(len,nets))}\n")
            for index, net in enumerate(nets):
                out.write(f"NetDegree : {len(net)} n{index}\n")
                for name, (x, y) in net.items():
                    out.write(f"  {name} B : {x} {y}\n")
    url_path = dataset if dataset == "adaptec3" else f"benchmarks/{dataset}"
    result = dict(dataset=dataset, macros=len(nodes), nets=len(nets),
                  selection="EAPlace 1024 selection file" if listing is not None else "ISPD terminal macros",
                  selection_file_size=len(listing) if listing is not None else None,
                  source=f"{SOURCE}/{url_path}.tar.gz")
    manifest.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    print(prepare(args.dataset, args.root / "downloads" / f"{args.dataset}.tar.gz",
                  args.root / "data", args.root / "eaplace"), flush=True)
