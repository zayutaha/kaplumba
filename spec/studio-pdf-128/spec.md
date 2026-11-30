# Studio PDFs up to 128 pages

## Goal

Open and ask questions about up to 128 attached PDF pages in Studio, keeping a separate image at the existing rendering scale for each page.

## Restrictions

Keep the existing model, settings, image scale, byte limits, memory guard, page order and prefix caching. Keep the pre-existing shared request budget semantics. The expanded PDF and any other vision input must fit the existing context and payload budgets.

## Requirements and acceptance

1. Raise the shared PDF and vision span limits to 128 in the Studio gateway, API and native engine. Preserve consistent validation across all three.
2. A 128-page synthetic PDF passes real Studio preflight and reaches the model with its last page present. A 129-page PDF and files whose combined total exceeds 128 are rejected. A small PDF continues to work.
3. Build from the installed engine's source lineage. Check the wire boundary in an isolated fixture before restarting the idle live service. Back up the matching Python and native files and keep a restore path.

## Open questions

None. The user chose one image per page over pairing.
