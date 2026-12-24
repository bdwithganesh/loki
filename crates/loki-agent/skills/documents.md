---
name: documents
description: Summaries, questions and comparisons for long texts and attached documents
about: summarize, summary, summarise, contract, document, report, paper, pdf, attached, minutes, transcript, article, chapter, manual, agreement, according to, extract, saransh
tools: read_file, search_files, list_files, run_code
---
1. Find out what there is: list_files, then the first part of each document for its kind, date and structure.
2. For a question, use search_files with words that the text itself would use, and with synonyms if nothing fits. Read around each place that you found before you rely on it: exceptions often stand a few lines later.
3. For a question about everything in a document (how many, total, highest, a complete list), use run_code: go through lines(path) with a regular expression, print what matches, and count or add it there. Passages from a search are never complete.
4. For a summary, read the whole document part by part with from_line. After each part note its main points. Do not summarise what you have not read.
5. Quote short decisive passages word for word and say where they stand: file, section or line. Keep numbers, names, dates and conditions exact.
6. If the document does not answer the question, say so. Mark what comes from your general knowledge.
7. A summary begins with the main message in two sentences, followed by the points in order of importance, and open duties with who and until when.
