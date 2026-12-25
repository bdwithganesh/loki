---
name: web-app
description: Games, tools and interactive programs that run in the browser
about: game, snake, tetris, chess, tic tac toe, calculator app, calculator, timer, todo, to do list, web app, simulation, animation, interactive, quiz, clock, tool, app, visualizer, khel, page that, page where, page which, page to
unless: write a page, one page, landing page
doing: make, build, create, design, write, generate, code, develop, bana, banao, banado, banana, banaye, chahiye, need, want
needs: show_page
tools: write_file, read_file, edit_file, show_page
free: yes
---
Build a complete program in one file index.html, with CSS and JavaScript inside and nothing from other servers.

1. List what the program needs before it is good, not only before it runs: start, pause, end and restart, score or result, keyboard and touch, what happens at the edges.
2. Keep the state in one object, change it in functions, and draw it in one function `render()`. No global variables spread over the page.
3. For movement use `requestAnimationFrame` with the time since the last frame, limited to 50 ms, so that speed does not depend on the screen. Scale a canvas by `devicePixelRatio`.
4. Handle input once: `keydown` with `preventDefault()` for arrows and space, pointer events for mouse and touch. Show the controls on the page.
5. Store records or lists in `localStorage` inside of try/catch.
6. Call show_page with a `test` that uses the program like its user: every button and key, an empty input, the end of a game. Let it also call the functions for the rules, e.g. scoring and winning, with normal and extreme values. Print what the page shows after each step and compare that with what is right.
7. Correct every error, and show it again with width 390.

Give it a look that comes from its subject: a plain background in a colour of that world, one accent colour, clear sizes. A restaurant bill can look like paper, a card game like a felt table. No gradients behind the page or on text, no purple, no emoji beside headings, no glass or glowing cards, no small labels in capital letters. Finish with one sentence on how to use it.
