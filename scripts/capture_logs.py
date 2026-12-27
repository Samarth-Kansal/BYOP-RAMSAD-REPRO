"""Keep the small preparation log and version identifiers free of machine-specific paths."""

from prepare_benchmark import WORK, RESULT, ROOT, PIN
import chronos_model
import mpnet_model

with (RESULT / "preparation.log").open("w") as log:
    print("Upstream", PIN, file=log)
    print("Chronos-2", chronos_model.REVISION, file=log)
    print("MPNet", mpnet_model.REVISION, file=log)
    for file in (
        "prepare_pilot.log",
        "pilot/text.log",
        "prepare_id.log",
        "id/text.log",
        "fixed.log",
        "ood.log",
        "full.log",
    ):
        print("\n", file, file=log)
        for line in (WORK / file).read_text().splitlines():
            if line.strip() and not line.startswith("Batches:"):
                print(line.replace(str(ROOT.parent), "<workspace>"), file=log)
