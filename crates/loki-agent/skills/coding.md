---
name: coding
description: Programs in any language: new functions, bugs, tests, reviews
about: function, bug, code, script, program, algorithm, regex, sql, query, class, unit test, tests, refactor, compile, error, exception, stack trace, python, javascript, typescript, rust, java, golang, c++, bash, api, endpoint, leetcode, implement
doing: write, fix, implement, create, make, build, debug, refactor, review, test, add, change, optimize, explain, convert, port, solve, correct, why, bana, banao, likho, likh, theek
tools: run_code, list_files, read_file, search_files, write_file, edit_file, run_command
---
1. Understand first. In an existing project, search and read the code around the place, and its tests, before you change anything. Follow its style and use what it already has.
2. For a bug, find the cause before you change code: reproduce it, follow the wrong value back to where it begins, and correct that place, not the symptom.
3. Decide the edge cases before you write: empty input, one element, duplicates, negative numbers, very large input, Unicode, missing files. Write code that handles them.
4. Make the smallest change that does the whole job. Clear names, no comments that repeat the code, no placeholders like "rest of the code here".
5. Prove it. Run the tests or the program with run_command if you have it. Otherwise run the logic with run_code, in JavaScript even if the program is in another language, with four or five cases in one short program, normal and extreme ones, and compare with results that you know. Correct the code until all cases pass, then answer.
6. Put programs of more than about 40 lines into a file with the right ending. A single function belongs into the answer only, complete and in one block.

In the answer give the code or the changed files, how you tested it and with what result. If something is untested, say so.
