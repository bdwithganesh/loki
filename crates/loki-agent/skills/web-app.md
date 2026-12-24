---
name: web-app
description: Games, tools and interactive programs that run in the browser
about: game, snake, tetris, chess, tic tac toe, calculator app, timer, todo, to do list, web app, simulation, animation, interactive, quiz, clock, tool, app, visualizer, khel, page that, page where, page which, page to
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
6. Test the rules, e.g. collisions, scoring, winning, with run_code: copy the pure functions there and print the results of normal and extreme cases.
7. Call show_page, correct every error it reports, and show it again with width 390.

Give it a look that fits the subject instead of a grey box on white. Finish with one sentence on how to use it.
