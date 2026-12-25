# Evaluation notes

These are the reported results for the frozen `heldout4` run documented with the Hugging Face release. The benchmark corpus, reference labels, and evaluation harness are not distributed in this repository, so these figures are not reproduced by the local demo.

## Setup

- 20 job ads and 100 ad-field cases across five fields. Ten ads came from a single source.
- The rules and skills dictionary were frozen before scoring. A single AI annotator labelled the reference set without access to the rules or dictionary. The labels were not human-reviewed.
- The main run supplied the job title separately. A repeat on the same 20 ads used pasted text alone, as the browser UI does. The five-field F1 changed from 0.868 to 0.857. Title F1 changed from 0.900 to 0.865. The other four field scores did not change.

| Field (supplied-title run) | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Five fields combined | 0.875 | 0.862 | 0.868 |
| Job title | 0.900 | 0.900 | 0.900 |
| Years of experience | 0.857 | 0.750 | 0.800 |
| Education level | 1.000 | 1.000 | 1.000 |
| Education field | 0.700 | 0.875 | 0.778 |
| Work mode | 0.900 | 0.818 | 0.857 |
| Skills (experimental, 170 labelled skills) | 0.305 | 0.488 | 0.376 |

The original check reports 81 of 81 emitted evidence spans matched the source at their recorded offsets. This is an offset check, not a guarantee that the selected text justifies every prediction. A title counted as correct when it matched the reference or was a prefix ending at a word boundary. Skills were scored separately using micro-averaging at the skill level.

## Release artifact hashes

The browser computes hashes for the fetched files and shows the extractor and dictionary fingerprints in its footer. The four files below are unchanged from the app release used to prepare this repository.

```
24958d001be083255a1a5917c3c678f88e38b6caf52f2ce3309f18be52ef77d0  index.html
67d434c84c95f6519bf8ce1e621dd97272e3404203f18b67134b36328d5290ce  app.py
b30de550a75908f3a24d28094e8eb3d392d9dfe409654ef5ffec1aca6e10df2d  extractor.py
a5a76d6110f608d9a3ffe67a21232f913f99fc2807d1e0b5e23324971f0e992b  skills-dict.json
```
