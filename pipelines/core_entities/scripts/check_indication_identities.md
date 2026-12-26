<!-- NOTE: This file was partially generated using AI assistance. -->
# Check three reported on-label identities before release

Use this optional, offline review when comparing an indications-list export with
[MATRIX #2347](https://github.com/everycure-org/matrix/issues/2347).
The publication node passes the list through. Matrix generation joins on
`source_ec_id` and `target`. Changing a display name alone leaves those keys intact.

From `pipelines/core_entities`, start with the local public train Parquet file.
Export records using the project's PyArrow dependency, then run the check.

```sh
# NOTE: This snippet was partially generated using AI assistance.
python -c 'import json, pyarrow.parquet as pq
rows = pq.read_table("train-00000-of-00001.parquet", columns=["ec_id", "target", "on_label"])
print(json.dumps(rows.to_pylist()))' > indications.json
python scripts/check_indication_identities.py indications.json
```

The checker itself uses only the Python standard library. Input is a JSON array
of records. Keep EC IDs as strings, including leading zeroes, and use JSON booleans.
The optional display and index fields have no effect.

- **1** means coverage is complete and at least one reported pair recurs with
  `on_label=true`. Inspect
  each hit against the source below. `record` counts from 1 in the input array,
  independently of the stored pandas index.
- **2** means malformed input or incomplete coverage. A watched EC ID with no
  on-label row needs review even if the remaining pairs look clean. Inspect
  `hits` alongside `missing_on_label` for incomplete exports. A watched on-label
  row outside the expected seven-digit MONDO namespace also needs review.
  Invalid input stops the check with an error on stderr and no JSON summary,
  even if an earlier record matched.
- **0** means all three EC IDs have on-label rows and none repeats a reported
  pair. Other targets, identity changes, and label scope still need curation.

## What coverage means

The checker needs one on-label row per watched EC ID. It cannot tell whether
the export contains every row for that ID. It accepts `EC:` followed by one or
more digits and compares IDs exactly. For example, dropping the leading zero
in `EC:01053` gives a different ID, `EC:1053`. If another on-label row still
covers `EC:01053`, the check can return 0 despite the corrupted ID. Verify ID
format and export completeness separately.

Only watched on-label rows receive a target format check. A seven-digit MONDO
code passes that check even if the term does not exist. The script does not
look up synonyms, validate mappings or assess clinical indications.

## Evidence to revisit before changing the check

The identifiers in the script and tests are a projection of the
[Every Cure Indications List, train, ac939696](https://huggingface.co/datasets/everycure/indications-list/tree/ac939696773dfcf2d3dd9801981bff2ca3fc8fcd),
by Every Cure, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The tests also construct synthetic variants. Each row below points to an FDA
label record, section 1. Review the full qualifiers in that version and check
for newer labels before interpreting a hit.

| EC ID | Reported target | US label reference |
| --- | --- | --- |
| EC:01053 | MONDO:0013187 | [GALAFOLD, SPL v18](https://api.fda.gov/drug/label.json?search=id:2da6bbb5-63ae-4405-a1ad-25429b9f7139) |
| EC:01177 | MONDO:0007037 | [XENPOZYME, SPL v10](https://api.fda.gov/drug/label.json?search=id:ce8d4153-ce95-43c4-9672-e1e951ebcdaa) |
| EC:01247 | MONDO:0013187 | [ELFABRIO, SPL v7](https://api.fda.gov/drug/label.json?search=id:ca12aa63-7344-4996-bfb4-d2289c245f4a) |

The synonym control uses “Fabry disease” and “Anderson-Fabry disease” for
[MONDO:0010526](https://www.ebi.ac.uk/ols4/api/ontologies/mondo/terms?obo_id=MONDO%3A0010526).
Names and concept IDs from the [Mondo Disease Ontology](https://github.com/monarch-initiative/mondo#license),
release 2026-12-01, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
are used only as reference metadata. The test data do not define replacement
rows. This check never edits an export or changes the publication pipeline.
