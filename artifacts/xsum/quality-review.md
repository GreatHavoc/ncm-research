# XSum output review

Four generated summaries were reviewed against their source previews and references. None was publishable without a rewrite.

| Source | Main result | ROUGE-L |
| --- | --- | --- |
| Housing for prison leavers | Coherent wording, but it replaces the housing shortage with an unsupported claim about rising bed availability | 0.233 |
| Edinburgh firearms seizure | Some facts survive, but syntax is broken and the court appearance and cash seizure are missing | 0.611 |
| Chicago kidnapping case | Severe repetition and contradictory victim description; bail denial and the Facebook stream are missing | 0.350 |
| West Brom appointment | Main appointment and person are missing; unsupported coaching role and timing are added | 0.270 |

Mean ROUGE-L is 0.366. The score overstates usefulness because lexical overlap does not detect unsupported claims or missing main events. Sample 3 also has an incomplete source preview, so the model could not recover the appointment from the supplied prefix.

The summaries are concise and sometimes grammatical. They fail on factual selection, grounding, entity roles, and reliable completion. This is below a modern GPT-level summarizer.
