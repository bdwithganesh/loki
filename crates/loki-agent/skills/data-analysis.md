---
name: data-analysis
description: Questions about tables, CSV and JSON files, statistics and charts
about: csv, tsv, spreadsheet, excel, dataset, data set, this data, the data, this table, the table, average, median, revenue, sales, statistics, correlation, chart, graph, plot, trend, outlier, percentile
first: run_code
tools: run_code, write_file, show_page
unless: write a sentence, write one sentence, write a paragraph, write a poem, write a story, write exactly, write a text, write an email, does not contain the letter, bullet points, markdown table, write a haiku
---
1. Look at the data first: read_file describes the columns of a table. `csv(path)` gives an array of objects with the column names and real numbers. Do not guess names or formats.
2. Numbers with currency signs, thousands separators or a decimal comma are still texts: convert them. Dates may have several formats. Count empty and strange values before you use a column.
3. Compute everything in run_code over all rows. Never estimate from the rows that you have seen.
4. Check the result a second way: parts must add up to the total, counts to the number of rows, and extreme values must exist in the data. Say how many rows you left out and why.
5. Answer the question in the first sentence, with number and unit. Then the few numbers that explain it, as a small table. Name what surprises, but only what a number of the table shows: for each "more than", "overtook", "in October" or "every month", look at the two numbers again before you write it. If a column can tell why (more sold or a higher price, one place or all), compute it. Say that the data cannot tell something only if the question asks for it and no column has it.
6. If a chart helps, write it as an SVG or HTML file: bars for comparisons starting at zero, lines for time, direct labels, one accent colour, a title that says the finding. Compute coordinates in run_code, and show it with show_page if you have it.
