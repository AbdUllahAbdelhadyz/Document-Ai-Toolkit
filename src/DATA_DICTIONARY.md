# Extracted page data dictionary

Version 1.0 covers each record in `extracted_pages.jsonl`, `review_required.jsonl` and
`pages/<page_id>.json`. Validate each object against `extracted_page.schema.json`
(JSON Schema Draft 2020-12). JSONL uses UTF-8, one object per line. The individual
files use indentation. All fields are present. In the tables below, `?` permits
JSON null, `[]` denotes an array, and a score is a number between 0 and 1 inclusive.
Null means unknown, unavailable or inapplicable. An empty array means no results
were recorded. Neither implies verified absence. Preserve text as Unicode and
retain the exact spelling of numeric strings, fractions, identifiers and prices.

## Identity, paths and geometry

| Field | Type | Meaning |
|---|---|---|
| schema_version | string | Version of this projection. The evidence has its own schema version. |
| page_id | string | Filename-derived key within the dataset. Join to `pages.jsonl` by this key and check the image digest. |
| filename | string | Unmodified input basename, including extension. |
| image | string? | Byte-for-byte source copy under `originals/`, named by digest and extension. |
| sha256 | string? | Lowercase SHA-256 of the original file bytes as recorded at extraction. |
| width, height | integer? | Stored image size in pixels, possibly unknown for failed pages. |
| printed_page_number | string? | Extracted printed label. No sequence number is substituted. |
| duplicate_of | string? | First page ID with the same file digest in the run. |
| status | string | `complete` means enabled stages finished, `partial` retains intermediate results after errors, `failed` records a processing failure. Completion does not establish accuracy. |
| blank | string | `blank` for a uniform white raster, `candidate` for a possible blank still processed, `nonblank` for other processed content, `unknown` when undecided. |

Resolve **all** `image` and `crop` values against the directory containing
`extracted_pages.jsonl` (normally `outputs/`), including when opening a file
inside `pages/`. Paths use forward slashes. Null paths have details in
`unresolved.asset_issues`. The unchanged evidence uses its original conventions,
including workspace-relative crop paths and potentially machine-local metadata.

Region IDs are strings unique within a page. Always qualify them with `page_id`.
Blocks, accepted lines, tables, price lists, catalog entries, figures and symbols
share `id`, `bbox` and `review` (boolean flag for human inspection). A box is four
integers `[left, top, right, bottom]` in the original stored raster before EXIF
rotation or deskew. Origin is upper left, x increases right and y increases down.
Left and top are inclusive, right and bottom exclusive. Use
`image[top:bottom, left:right]` with `0 <= left < right <= width` and
`0 <= top < bottom <= height`. This applies to cell and exclusion boxes too.
The source Page validator checks bounds and references beyond JSON Schema.

## Text and evidence

| Collection | Fields and types | Meaning |
|---|---|---|
| text_blocks (region[]) | order integer?, type string | Ascending one-based reading order. Null orders follow in source order. Types include headings, running headers, paragraphs, captions, references, signatures, catalog fields and prices. The schema lists all labels. |
| text_blocks | text string?, normalized string?, normalization_notes string[] | Accepted transcription after regional review, separate normalized reading and notes on changes such as long s or alternate spelling. |
| text_blocks | line_ids string[], layout_ids string[], reason string? | Accepted lines composing the block, layout regions in raw evidence and classification rationale. |
| lines (region[]) | text string?, score score?, reason string?, alternative_count integer | Selected reading, recognition confidence, selection rationale and number of alternative readings in the corresponding raw page line. Use blocks for reading order. |
| excluded_ocr (object[]) | id string, bbox box, text string?, category string, reason string | Separate evidence outside the accepted text. Categories are `adjacent_page`, `watermark`, `suppressed`, `uncertain`. Match by `excluded_ocr[].line.id` in the evidence to inspect the original detection. |

The full `pages.jsonl` and its workspace schema `config/page.schema.json` retain
the technical record. In particular, follow each line's `evidence_ids` to
`raw_lines[].id` where available. Use `alternatives`, polygons, layout, model
metadata, transforms, generated suggestions and diagnostics there for disputes.
Older source records may lack evidence added in raw schema 1.1.

In newer evidence records, `metadata.critical_fields[line_id]` retains the selected
original and refined readings, the original source ID, boundary decisions and
measurements indexed by zero-based occurrence within the line. A revised line
has a null score because the whole-line model did not emit that transcription.
Each measurement records its original span after boundary repair, alternatives,
search window, native alternatives, regional readings and decision reason.
Regional IDs beginning with `critical:` refer to these embedded predictions.
The box is an original-pixel search area with context. The scale and variant
describe recognizer input. Numerator and denominator boxes may share a divider
pixel. Optional digit examples name their own source lines and correlation scores.
`parsed.normalized` uses slash fractions and dimension separators. `parsed.exact`
lists rational strings in axis order. A null parse leaves the public value null.
All machine proposals require review.

`metadata.catalog_checks[entry_id]` identifies the price line, alternative currency
markers, vertical distances in pixels, local column edge, OCR leader evidence
and ambiguity reasons. Item spans are half-open character offsets. A merged OCR
line can support both item and description cells. Source boxes may overlap.

## Tables and catalogs

| Collection | Fields and types | Meaning |
|---|---|---|
| tables (region[]) | method string, structure string[], score score?, cells cell[] | Table detection method, structure tokens, available model confidence and grid cells. |
| price_lists (region[]) | columns string[], entry_ids string[], cells cell[] | Ordered column labels and catalog entry IDs in row order, with a separate grid of extracted values. |
| cells | row, column integers | Zero-based top-left grid indices. In price lists index into entry_ids and columns respectively. |
| cells | rowspan, colspan integers | Positive counts of covered rows and columns, including the starting cell. |
| cells | text string?, bbox box?, line_ids string[] | Cell reading, source pixel bounds when known and supporting line IDs. |
| catalog_entries (region[]) | text string, line_ids string[] | Combined entry reading and accepted source lines. |
| catalog_entries | item_number string?, product_name string?, description string?, product_source string[] | Printed item identifier, product label, descriptive text and supporting product line IDs. |
| catalog_entries | price string?, price_text string?, currency string? | Parsed amount as text, original price token and currency marker. |
| catalog_entries | currency_source string?, currency_evidence string[] | `printed` for a visible marker or `inferred_column` for a proposed shared currency. Evidence refers to line IDs. |
| catalog_entries | units string?, measurements object[], figure_reference string? | First identified unit, individual measurements and proposed printed figure label. The label is distinct from a region ID. |
| measurements | text string, value string?, unit string, line_id string | Accepted transcription, numeric expression as a string when resolved, unit and source line. A stacked fraction can appear as a slash fraction. |
| measurements | alternatives string[], review boolean | Other candidate readings and inspection flag. |

## Visual objects and links

| Collection | Fields and types | Meaning |
|---|---|---|
| figures, symbols (region[]) | crop string?, method string | Preserved PNG under `figures/` or `symbols/` and detection method. |
| figures | reference string?, reference_line string?, caption string? | Printed reference number, supporting line ID and nearby caption text. |
| figures | description string?, description_source string?, description_entry string? | Proposed description, provenance (`linked_catalog_text` or `generated`) and supporting catalog entry ID. A derived description is separate from printed text. |
| figures | needs_vlm boolean? | Extractor flag for further visual interpretation, null if absent from older evidence. |
| symbols | unicode string?, word string?, word_line string?, score score? | Proposed glyph, associated word, supporting line ID and confidence when available. |
| relationships (object[]) | source string, target string, kind string | Directed page-local ID pair. Kinds are `caption`, `printed_reference`, `catalog`, `word`, `heading` and `footnote`. Resolve IDs against this page and, for technical regions, the full evidence. |
| relationships | evidence string, review boolean | Link rationale and inspection flag. |

## Review and summary

| Field | Type | Meaning |
|---|---|---|
| review | boolean | Original page-level inspection flag. Nested review flags apply to their own object. |
| review_reason | string? | Page quality note from extraction, including the reason for a uniform blank. |
| order_verified | boolean? | Recorded verification state of reading order. A numbered block alone does not verify its position. |
| warnings, errors | string[] | Processing diagnostics. Local file paths are masked here. See the technical evidence for full messages. |
| unresolved | object | Pointers to specific gaps. Also inspect nullable fields and all review flags. |
| unresolved.unread_lines | string[] | Accepted or excluded line IDs with no reading. |
| unresolved.unordered_blocks | string[] | Blocks without an assigned order. |
| unresolved.figures | string[] | Figure IDs needing visual interpretation or lacking a description or reference. |
| unresolved.symbols | string[] | Symbol IDs lacking Unicode or an associated word. |
| unresolved.generated_count | integer | Number of generated suggestions or responses to inspect in the full page. |
| unresolved.asset_issues | string[] | Problems verifying or locating source bytes or crop files. |
| review_required | boolean | Selects the full page for `review_required.jsonl` under the rule below. |

The review subset includes any page or nested review flag, warning, error,
excluded detection, unresolved item, incomplete status, candidate or unknown
blank status, or missing accepted lines on a nonblank page. This is a quality
control filter. Neither value grants training approval. Keep human decisions
separate. The existing training queue in `review_queue/index.jsonl` records
target hashes and training exclusions, so its membership can differ.

`extraction_summary.json` contains integer counts. `pages` is the total.
`complete`, `partial` and `failed` partition that total. `blank` counts confirmed
uniform blanks, `blank_candidates` counts candidates, and `review_required`
counts records in the review subset. These can overlap processing statuses.
`asset_issues` counts individual issue messages across all pages.
