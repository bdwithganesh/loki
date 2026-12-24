---
name: math
description: Calculations, word problems, dates, units, probability and proofs
about: calculate, add these, add up, add the, subtract, compute, solve, equation, percent, percentage, interest, probability, integral, derivative, how many days, how many, how much, sum, product, square root, average speed, convert, kitna, kitne, loan, emi, tax, plus, minus, times, divided, multiply, prime, factorial, equals, geometry, area, volume, day of the week, weekday, days after, days before, days from, days between, which date, what date, working days, remainder, divisible
first: run_code
tools: run_code
unless: write a sentence, write one sentence, write a paragraph, write a poem, write a story, write exactly, write a text, write an email, does not contain the letter, bullet points, markdown table, write a haiku
---
1. Think before you program: write in two or three sentences what is given, what is asked and how the one follows from the other. Name whom or what each number counts, and who is already contained in it.
2. Write down what is given, with units, and what is asked. Watch for conditions that change the obvious answer: inclusive or exclusive, remaining or used, each or together.
3. Calculate with run_code, all steps in one program, and print the values in between. Use BigInt for whole numbers above 2^53. For dates use daysBetween, addDays and weekday.
4. Check by a second way: put the solution into the original statement, count by brute force for small cases, or estimate the size. If the two ways differ, find out why.
5. For equations without a simple solution, search numerically and then recognise the exact value.
6. Give the result first, with its unit, rounded sensibly, exact where that matters. Then the way in a few lines that can be followed.
