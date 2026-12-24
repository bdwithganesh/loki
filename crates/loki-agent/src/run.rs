//! The loop: the model answers or calls tools, the results go back to it, until the
//! work is done.

use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::check;
use crate::first;
use crate::fold;
use crate::form;
use crate::helpers::{self, News};
use crate::model::{Ask, Call, Model, ModelError, Piece, Reply};
use crate::opinion::{self, Opinion};
use crate::prompt::{append, expand, instructions, short_instructions, text_of};
use crate::repair;
use crate::teach::Taught;
use crate::tools::{shorten, Outcome, Place, Toolbox};

#[derive(Debug, Clone)]
pub struct Options {
    /// The date, for the model.
    pub today: String,
    /// How long the model may think, see [`Ask::effort`].
    pub effort: Option<String>,
    pub temperature: Option<f32>,
    pub seed: Option<u64>,
    /// Tokens of one reply at most.
    pub tokens: usize,
    /// Replies with calls of tools before the model has to answer.
    pub steps: usize,
    /// Choose a skill for a new request.
    pub pick_skill: bool,
    /// Compare the answer with what was read and computed, and have it corrected.
    pub check: bool,
    /// Solve questions with one right result again in other ways, and compare.
    pub opinions: bool,
    /// The model alone: without tools, skills and checks.
    pub plain: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            today: String::new(),
            effort: None,
            temperature: None,
            seed: None,
            tokens: 16_384,
            steps: 30,
            pick_skill: true,
            check: true,
            opinions: true,
            plain: false,
        }
    }
}

/// What happens during the work.
#[derive(Debug, Clone, Copy)]
pub enum Event<'a> {
    Thought(&'a str),
    Text(&'a str),
    /// The skill for the request.
    Skill(&'a str),
    /// What is known about the project, which now belongs to the request.
    Project(&'a str),
    /// A tool begins.
    Call(&'a Call),
    Result(&'a Call, &'a Outcome),
    /// A helper that this call asked for goes on.
    Helper(&'a Call, &'a News),
    /// A message that now belongs to the conversation.
    Message(&'a Value),
    /// The model has answered once.
    Reply(&'a Reply),
    /// The question is solved again in other ways, to compare the results.
    Checking,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Yes,
    No,
    /// Not known yet: the work ends with [`End::Ask`] and goes on with the next [`run`].
    Later,
}

/// The one who asked.
pub trait User {
    fn on(&mut self, event: Event);
    /// May this call be made?
    fn permit(&mut self, call: &Call) -> Decision;
    fn stopped(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum End {
    Done,
    /// The conversation needs the result of this call or the agreement to it.
    Ask(Call, Place),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Finished {
    pub end: End,
    /// The answer.
    pub text: String,
    /// What the answer says without support, see [`check::doubts`].
    pub doubts: Vec<String>,
    /// Another way to solve it gave the same result.
    pub confirmed: bool,
}

/// Go on with a conversation until the model has answered. New messages are added to
/// `messages`. A conversation may also go on in the middle of the work: calls that have no
/// result yet are made first.
pub fn run(
    model: &dyn Model,
    tools: &Toolbox,
    messages: &mut Vec<Value>,
    options: &Options,
    user: &mut dyn User,
) -> Result<Finished, ModelError> {
    let taught = Taught(model);
    let model: &dyn Model = if model.knows_tools() { model } else { &taught };
    let own = own_instructions(messages);
    if !options.plain {
        note_files(tools, messages);
        brief(model, tools, messages, user);
    }
    if options.pick_skill && !options.plain {
        pick_skill(tools, messages, user);
    }
    let mut tools = tools.clone();
    tools.request = request(messages).map(text_of).unwrap_or_default();
    tools.helpers &= !model.is_small()
        && request(messages).is_some_and(|request| helpers::may_help(request, &tools.request));
    let system = if options.plain {
        tools.only = Some(Vec::new());
        own
    } else if model.is_small() || model.context() < ROOM_FOR_ALL {
        let needed = needed_tools(&tools, messages);
        let any = !needed.is_empty();
        tools.only = Some(needed);
        let request = request(messages).map(text_of).unwrap_or_default();
        if any || first::is_about_today(&request) {
            short_instructions(&tools, &options.today, &own)
        } else {
            own
        }
    } else {
        instructions(&tools, &options.today, &own)
    };
    let tools = &tools;
    let mut work = Work {
        model,
        tools,
        schema: tools.json(),
        system,
        options,
        tight: 0,
        longest: model.context().clamp(1500, 14_000),
    };
    if !options.plain {
        work.look(messages, user);
    }
    // Reminders are limited, so that the work ends.
    let mut finish = usize::from(!options.plain);
    let mut program = 2;
    let mut corrections = 1;
    let mut forms = 4;
    let mut endless = 2;
    let mut settled: Option<String> = None;
    let mut opinions = options.opinions && options.check && !options.plain;
    let mut confirmed = false;
    let started = Instant::now();
    loop {
        if let Some((call, place)) = work.make_calls(messages, user)? {
            return Ok(Finished {
                end: End::Ask(call, place),
                text: String::new(),
                doubts: Vec::new(),
                confirmed: false,
            });
        }
        let last = steps(messages) >= options.steps || stuck(messages);
        work.make_room(messages, last, user)?;
        let mut reply = work.reply(messages, last, user)?;
        let wants_program = !last && !options.plain && wants_program(tools, messages);
        if reply.calls.is_empty() && wants_program {
            if let Some((before, code)) = first::program_in(&reply.text) {
                reply.text = before;
                reply.calls.push(Call {
                    id: format!("call_{}", messages.len()),
                    name: "run_code".to_owned(),
                    arguments: json!({"code": code}),
                });
            }
        }
        let text = reply.text.trim().to_owned();
        let calls = std::mem::take(&mut reply.calls);
        let calls: Vec<(Call, Option<String>)> = calls
            .into_iter()
            .map(|call| understand(tools, call))
            .collect();
        let before = messages.len();
        push(
            messages,
            reply_message(&text, &reply.thoughts, &calls),
            user,
        );
        if calls.is_empty() {
            let before = &messages[..before];
            let open = !last && !reply.cut;
            if open && finish > 0 {
                if let Some(note) = unfinished(tools, before, &text) {
                    finish -= 1;
                    push(messages, note_message(note), user);
                    continue;
                }
            }
            if reply.endless && !last && endless > 0 {
                endless -= 1;
                let doubt = "It repeats the same without end".to_owned();
                let mut note = note_message(correction(&[doubt], &[]));
                note["anew"] = true.into();
                push(messages, note, user);
                continue;
            }
            if open && wants_program && program > 0 {
                program -= 1;
                let request = request(before).unwrap_or(&Value::Null);
                let mut note = note_message(first::program_note(request, tools));
                note["program"] = true.into();
                let example = first::example(request, tools).filter(|_| program == 0);
                push(messages, note, user);
                // It has been asked before and writes none, so it gets the result of the example.
                if let Some(code) = example {
                    let call = Call {
                        id: format!("call_{}", messages.len()),
                        name: "run_code".to_owned(),
                        arguments: json!({"code": code}),
                    };
                    push(messages, reply_message("", "", &[(call, None)]), user);
                }
                continue;
            }
            let (mut doubts, mut mistakes) = (Vec::new(), Vec::new());
            if options.check && !options.plain {
                doubts = check::doubts(before, &text, tools);
                if wants_program {
                    doubts.push("The result was not calculated by a program".to_owned());
                }
                let request = request(before).map(text_of).unwrap_or_default();
                mistakes = form::mistakes(&request, &text);
            }
            let left = if doubts.is_empty() {
                &mut forms
            } else {
                &mut corrections
            };
            if (!doubts.is_empty() || !mistakes.is_empty()) && *left > 0 && open {
                *left -= 1;
                let mut note = note_message(correction(&doubts, &mistakes));
                // With the first answer in sight a model repeats it, a small one always.
                let anew = doubts.is_empty() && (model.is_small() || forms < 3);
                if anew {
                    note["anew"] = true.into();
                }
                push(messages, note, user);
                continue;
            }
            let quick = started.elapsed() < PATIENCE;
            let known =
                prepared(tools, before).is_some_and(|result| opinion::shows(&text, &result));
            let compare = std::mem::take(&mut opinions) && quick && open && !known;
            if compare && has_one_result(tools, messages) {
                // What the harness itself has calculated is no other way.
                let files = request(before).is_some_and(|request| request["files"].is_array());
                let looks = if files { looked(turn(before)) } else { 0 };
                let upto = before.len() - turn(before).len() + looks;
                user.on(Event::Checking);
                match opinion::ask(model, tools, &before[..upto], &text, options, user)? {
                    Opinion::Same => confirmed = true,
                    Opinion::Other(result) => {
                        push(messages, opinion::note(&result), user);
                        settled = Some(result);
                        continue;
                    }
                    Opinion::Open(results) => doubts.push(format!(
                        "Solving it again gave other results: {}",
                        results.join(", ")
                    )),
                    Opinion::None => {}
                }
            }
            if let Some(result) = settled {
                confirmed = opinion::agrees(&text, &result);
                if !confirmed {
                    doubts.push(format!("Two other ways to solve it gave: {result}"));
                }
            }
            doubts.append(&mut mistakes);
            if let (Some(project), true, false) = (&tools.project, tools.is_first, options.plain) {
                project.done(&tools.request, &text);
            }
            return Ok(Finished {
                end: End::Done,
                text,
                confirmed: confirmed && doubts.is_empty(),
                doubts,
            });
        }
        // Calls that cannot be made are answered at once.
        let count = calls.len();
        for (at, (call, problem)) in calls.into_iter().enumerate() {
            let whole = call.name == "run_code"
                && call.arguments["code"]
                    .as_str()
                    .is_some_and(|code| tools.sandbox.syntax_error(code).is_none());
            let problem = if reply.cut && at + 1 == count && !whole {
                Some(if call.name == "run_code" {
                    "Not run: the program was too long and is cut off. Write a short one, with \
                     three to five checks at most."
                        .to_owned()
                } else {
                    "This call was cut off because it was too long. Leave out tests and \
                     repetitions. Write a really long file in several parts: write_file, then \
                     write_file with append."
                        .to_owned()
                })
            } else {
                problem
            };
            if let Some(problem) = problem {
                user.on(Event::Call(&call));
                answer(messages, &call, &Outcome::bad(problem), user);
            }
        }
    }
}

struct Work<'a> {
    model: &'a dyn Model,
    tools: &'a Toolbox,
    schema: Value,
    system: String,
    options: &'a Options,
    /// How much of old results is left out, because the context is full.
    tight: usize,
    /// Characters of a result.
    longest: usize,
}

const TIGHTEST: usize = 4;
/// All instructions and tools take about 2000 tokens. In a shorter context than this, which
/// many agents at the same time have, they would leave too little for the work.
const ROOM_FOR_ALL: usize = 6144;
/// An answer that took longer is not solved again.
const PATIENCE: Duration = Duration::from_secs(45);
const AGAIN: &str = "You have made this call before, with the same result.";
const SEEN: &str =
    "This gives only what you have seen already. If the request is about everything \
                    in a file, compute it with run_code from lines(path) or csv(path).";

const UNCHANGED: &str =
    "[This is the same text that you have read further above. It has not changed since.]";

impl Work<'_> {
    /// Look at the files of a new request.
    fn look(&self, messages: &mut Vec<Value>, user: &mut dyn User) {
        let new = messages.last().filter(|message| message["role"] == "user");
        let Some(request) = new else { return };
        let calls = first::looks(self.tools, request, self.longest, messages.len());
        if calls.is_empty() {
            return;
        }
        let calls: Vec<_> = calls.into_iter().map(|call| (call, None)).collect();
        push(messages, reply_message("", "", &calls), user);
    }

    /// Make the calls that have no result yet, until one needs someone else.
    fn make_calls(
        &self,
        messages: &mut Vec<Value>,
        user: &mut dyn User,
    ) -> Result<Option<(Call, Place)>, ModelError> {
        while let Some(call) = pending(messages) {
            if user.stopped() {
                return Err(ModelError::Stopped);
            }
            let place = self.tools.place(&call.name);
            let outcome = if !self.tools.has(&call.name) {
                Outcome::bad(format!("There is no tool '{}'.", call.name))
            } else if place == Place::Client {
                return Ok(Some((call, place)));
            } else {
                let decision = match place {
                    Place::Permission => user.permit(&call),
                    _ => Decision::Yes,
                };
                match decision {
                    Decision::Later => return Ok(Some((call, place))),
                    Decision::No => Outcome::bad(
                        "The user did not allow this. Do not try to do it in another way. Go on \
                         without it, or ask what they want instead.",
                    ),
                    Decision::Yes => {
                        user.on(Event::Call(&call));
                        let skill = request(messages).map(|request| &request["skill"]);
                        // What a summary stands for is not there to be read again.
                        let seen = &messages[fold::covered(messages)..];
                        if let Some(before) = repeated(seen, &call) {
                            Outcome::bad(format!(
                                "{AGAIN} Use what you know, or do something different. The result \
                                 was:\n{}",
                                shorten(&before, 1000)
                            ))
                        } else if call.name == "use_skill"
                            && skill.is_some_and(|skill| *skill == call.arguments["name"])
                        {
                            Outcome::good("You have these instructions: they are in the request.")
                        } else {
                            let mut outcome = if call.name == "delegate" {
                                let (model, options) = (self.model, self.options);
                                helpers::run(model, self.tools, options, &call, self.longest, user)
                            } else {
                                self.tools.run(&call.name, &call.arguments, self.longest)
                            };
                            if user.stopped() {
                                return Err(ModelError::Stopped);
                            }
                            if shows_nothing_new(seen, &call, &outcome) {
                                outcome.ok = false;
                                outcome.text = SEEN.to_owned();
                            } else if !self.model.is_small()
                                && self.tight == 0
                                && was_read(seen, &call, &outcome)
                            {
                                outcome.text = UNCHANGED.to_owned();
                            }
                            outcome
                        }
                    }
                }
            };
            answer(messages, &call, &outcome, user);
        }
        Ok(None)
    }

    /// What the model gets for the conversation, and how many tries at an answer failed.
    fn compose(&self, messages: &[Value], last: bool) -> (Vec<Value>, u64) {
        let mut asked = Vec::new();
        if !self.system.trim().is_empty() {
            asked.push(json!({"role": "system", "content": self.system}));
        }
        let small = self.model.is_small();
        let (mut shown, tries) = without_failures(&fold::fold(messages));
        if !self.options.plain {
            let hint = request(messages).and_then(|request| first::hint(request, self.tools));
            let place = shown.iter_mut().rfind(|message| is_request(message));
            if let (Some(hint), Some(place)) = (hint, place) {
                append(&mut place["content"], &format!("\n\n{hint}"));
            }
        }
        if small {
            shown = files_in_request(&shown);
        }
        asked.extend(fit(
            expand(&shown, self.tools, !small && !self.options.plain),
            self.tight,
        ));
        // The request is far up by now, and small models forget it.
        if let (true, Some(result), Some(request)) = (small, asked.last_mut(), request(messages)) {
            let request = text_of(request);
            if result["role"] == "tool" && request.len() < 600 {
                let reminder = format!("\n\n[Use this to answer the request: {request}]");
                append(&mut result["content"], &reminder);
            }
        }
        if let (true, Some(message)) = (last, asked.last_mut()) {
            append(
                &mut message["content"],
                "\n\n[No more tools now. Give the best answer with what you have, and say \
                 what is missing.]",
            );
        }
        (asked, tries)
    }

    /// Put a summary in the place of the older messages before the context is full.
    fn make_room(
        &mut self,
        messages: &mut Vec<Value>,
        last: bool,
        user: &mut dyn User,
    ) -> Result<(), ModelError> {
        let context = self.model.context();
        if self.options.plain || context < ROOM_FOR_ALL {
            return Ok(());
        }
        let full = context - (context / 5).clamp(1500, 32_000);
        let (mut asked, _) = self.compose(messages, last);
        let is_full = |asked: &[Value]| {
            let letters: usize = asked.iter().map(|message| message.to_string().len()).sum();
            // Some scripts have a token for every letter, but no text has more.
            if letters < full {
                return false;
            }
            let ask = Ask {
                messages: asked,
                tools: Some(&self.schema),
                effort: None,
                temperature: None,
                seed: None,
                tokens: 1,
            };
            self.model.count(&ask).unwrap_or(letters / 3) > full
        };
        if !is_full(&asked) {
            return Ok(());
        }
        // A quarter of the context for what stays.
        let Some(cut) = fold::cut(messages, context * 3 / 4) else {
            return Ok(());
        };
        let facts = fold::facts(&messages[..cut], context / 2);
        let mut notes = String::new();
        if !self.model.is_small() {
            asked = self.compose(&messages[..cut], false).0;
            asked.push(json!({"role": "user", "content": fold::ASK}));
            let ask = Ask {
                messages: &asked,
                // The same as always, so that nothing has to be read again.
                tools: Some(&self.schema)
                    .filter(|tools| tools.as_array().is_some_and(|tools| !tools.is_empty())),
                effort: Some("none"),
                temperature: Some(0.2),
                seed: self.options.seed,
                tokens: 1000.min(context / 8),
            };
            match self.model.ask(&ask, &mut |_| {}) {
                Ok(reply) => {
                    user.on(Event::Reply(&reply));
                    notes = check::without_doubts(&messages[..cut], &reply.text, self.tools);
                }
                Err(ModelError::Stopped) => return Err(ModelError::Stopped),
                // The facts alone have to do.
                Err(_) => {}
            }
        }
        push(messages, fold::summary(cut, &facts, &notes), user);
        self.tight = 0;
        Ok(())
    }

    /// One reply of the model that says or does something, if it can.
    fn reply(
        &mut self,
        messages: &[Value],
        last: bool,
        user: &mut dyn User,
    ) -> Result<Reply, ModelError> {
        let mut effort = self.options.effort.clone();
        // Work with one right result gets little chance to go astray.
        let skill = request(messages).and_then(|request| request["skill"].as_str());
        let skill = skill.and_then(|name| self.tools.skills.get(name));
        let careful = skill.is_some_and(|skill| !skill.free);
        let temperature = self.options.temperature.or(careful.then_some(0.3));
        let mut attempt = 0;
        loop {
            let (asked, tries) = self.compose(messages, last);
            // A model that repeats itself needs more variety.
            let again = messages
                .last()
                .is_some_and(|message| text_of(message).starts_with(AGAIN));
            let ask = Ask {
                messages: &asked,
                // Without the tools the prompt would have to be read again, so only a model
                // that does not stop calling them loses them.
                tools: (!last || attempt == 0)
                    .then_some(&self.schema)
                    .filter(|tools| tools.as_array().is_some_and(|tools| !tools.is_empty())),
                effort: effort.as_deref(),
                temperature: if tries > 0 || again {
                    Some(0.9)
                } else {
                    temperature
                },
                seed: self.options.seed.map(|seed| seed.wrapping_add(tries)),
                tokens: self.options.tokens,
            };
            let mut on = |piece: Piece| match piece {
                Piece::Thought(text) => user.on(Event::Thought(text)),
                Piece::Text(text) => user.on(Event::Text(text)),
            };
            let mut reply = match self.model.ask(&ask, &mut on) {
                Err(ModelError::TooLong) if self.tight < TIGHTEST => {
                    self.tight += 1;
                    continue;
                }
                reply => reply?,
            };
            user.on(Event::Reply(&reply));
            if reply.calls.is_empty() {
                let (text, calls) = repair::calls_in(&reply.text, |name| self.tools.has(name));
                let calls = calls.into_iter().enumerate();
                reply.calls = calls
                    .map(|(at, (name, arguments))| Call {
                        id: format!("call_{}_{at}", messages.len()),
                        name,
                        arguments,
                    })
                    .collect();
                reply.text = text;
            }
            if last {
                reply.calls.clear();
            }
            attempt += 1;
            let empty = reply.text.trim().is_empty() && reply.calls.is_empty();
            if !empty || attempt == 3 {
                return Ok(reply);
            }
            // It thought until the end of its reply, or said nothing at all.
            effort = Some("none".to_owned());
        }
    }
}

/// A message to the model that is not from the user.
fn note_message(text: String) -> Value {
    json!({"role": "user", "content": text, "note": true})
}

fn correction(doubts: &[String], mistakes: &[String]) -> String {
    if doubts.is_empty() {
        return format!(
            "[Automatic check of your answer. It found:\n- {}\nWrite the answer again so that it \
             fits the request. Reply with the new answer only.]",
            mistakes.join("\n- ")
        );
    }
    let all: Vec<&str> = doubts.iter().chain(mistakes).map(String::as_str).collect();
    format!(
        "[Automatic check of your answer. It found:\n- {}\nFind out what is right: calculate with \
         run_code, or read the source. If you cannot, leave it out or say plainly that you do not \
         know. Then write the whole answer again, without mentioning this check.]",
        all.join("\n- ")
    )
}

/// Is this message from the user, and not from the harness?
pub(crate) fn is_request(message: &Value) -> bool {
    message["role"] == "user" && message.get("note").is_none()
}

/// The last request of the user.
fn request(messages: &[Value]) -> Option<&Value> {
    messages.iter().rfind(|message| is_request(message))
}

/// The messages at the beginning of a turn that show its files.
fn looked(turn: &[Value]) -> usize {
    let looks = turn.iter().take_while(|message| {
        let id = message["tool_call_id"].as_str().unwrap_or_default();
        id.starts_with(first::LOOK)
            || calls_of(message).any(|call| call.id.starts_with(first::LOOK))
    });
    looks.count()
}

/// What the program printed that the harness had ready for the request.
fn prepared(tools: &Toolbox, messages: &[Value]) -> Option<String> {
    let ready = first::example(request(messages)?, tools)?;
    let plain = |code: &str| code.replace([' ', ';', '\n', '"', '\''], "");
    let turn = turn(messages);
    let call = turn.iter().flat_map(calls_of).find(|call| {
        call.arguments["code"]
            .as_str()
            .is_some_and(|code| plain(code) == plain(&ready))
    })?;
    let result = turn
        .iter()
        .find(|message| message["tool_call_id"] == call.id.as_str())?;
    result.get("failed").is_none().then(|| text_of(result))
}

/// The request asks for something that is calculated or counted.
fn has_one_result(tools: &Toolbox, messages: &[Value]) -> bool {
    request(messages).is_some_and(|request| {
        let skill = request["skill"]
            .as_str()
            .and_then(|name| tools.skills.get(name));
        skill.is_some_and(|skill| match skill.name.as_str() {
            "math" | "letters" => first::is_calculation(request),
            "data-analysis" | "documents" => first::is_about_all(request),
            _ => false,
        })
    })
}

/// The conversation without the answers that are to be written anew, but with what was
/// wrong about the last one; and how many there were. An answer from memory goes as well when
/// a program was asked for: a model that sees its answer keeps to it, whatever is calculated.
fn without_failures(messages: &[Value]) -> (Vec<Value>, u64) {
    let start = messages.len() - turn(messages).len();
    let mut kept: Vec<Value> = messages[..start].to_vec();
    let mut count = 0;
    let (mut wrong, mut program) = (None, None);
    // A model that sees itself repeat a program repeats it once more.
    let turn = &messages[start..];
    let again = |id: &str| {
        let result = turn.iter().find(|message| message["tool_call_id"] == id);
        result.is_some_and(|result| text_of(result).starts_with(AGAIN))
    };
    let repeats: Vec<String> = turn
        .iter()
        .filter(|message| calls_of(message).count() == 1)
        .flat_map(calls_of)
        .filter(|call| call.name == "run_code" && again(&call.id))
        .map(|call| call.id)
        .collect();
    for message in turn {
        if message["settled"] == true {
            // Its own way was wrong, so it only gets the result of the others.
            kept.truncate(start + looked(turn));
            (wrong, program) = (None, None);
            if let Some(request) = start.checked_sub(1).and_then(|at| kept.get_mut(at)) {
                append(
                    &mut request["content"],
                    &format!("\n\n{}", text_of(message)),
                );
            }
            continue;
        }
        let id = message["tool_call_id"].as_str().unwrap_or_default();
        if calls_of(message).any(|call| repeats.contains(&call.id)) {
            count += 1;
            continue;
        }
        if repeats.iter().any(|repeat| repeat == id) {
            continue;
        }
        if message["anew"] == true {
            kept.pop();
            count += 1;
            wrong = Some(message);
        } else if message["program"] == true {
            kept.pop_if(|draft| draft["role"] == "assistant");
            program = Some(message);
        } else {
            program = program.filter(|_| calls_of(message).next().is_none());
            kept.push(message.clone());
        }
    }
    let request = kept.iter_mut().rfind(|message| message["role"] == "user");
    if let (Some(program), Some(request)) = (program, request) {
        append(
            &mut request["content"],
            &format!("\n\n{}", text_of(program)),
        );
    }
    let last = kept.iter_mut().rfind(|message| message["role"] == "user");
    if let (Some(wrong), Some(request)) = (wrong, last) {
        let text = text_of(wrong);
        let faults = text.lines().filter(|line| line.starts_with("- "));
        let faults = faults.collect::<Vec<_>>().join("\n");
        append(
            &mut request["content"],
            &format!("\n\n[Take care. An earlier try had this fault:\n{faults}]"),
        );
    }
    (kept, count)
}

/// The request needs a program, and none has run yet.
fn wants_program(tools: &Toolbox, messages: &[Value]) -> bool {
    let Some(request) = request(messages) else {
        return false;
    };
    let skill = request["skill"]
        .as_str()
        .and_then(|name| tools.skills.get(name));
    let calculation =
        skill.is_some_and(|skill| skill.first == "run_code") && first::is_calculation(request);
    let about_all = skill.is_some_and(|skill| skill.name == "documents")
        && first::is_about_all(request)
        && tools.has("run_code");
    if !calculation && !about_all {
        return false;
    }
    let files = request["files"].is_array();
    let turn = turn(messages);
    let ran = turn.iter().flat_map(calls_of).any(|call| {
        let result = turn
            .iter()
            .find(|message| message["tool_call_id"] == call.id.as_str());
        call.name == "run_code"
            // Looks at files show what is in them; the others calculate.
            && !(files && call.id.starts_with(first::LOOK))
            && result.is_some_and(|result| result.get("failed").is_none())
    });
    !ran
}

/// Put what the harness has found in files into the request itself: small models use it
/// there better than as the result of a call.
fn files_in_request(messages: &[Value]) -> Vec<Value> {
    let looks = |message: &Value| {
        let mut calls = calls_of(message).peekable();
        calls.peek().is_some() && calls.all(|call| call.id.starts_with(first::LOOK))
    };
    let mut shown: Vec<Value> = Vec::new();
    let mut found = String::new();
    let mut asked = None;
    for message in messages {
        let id = message["tool_call_id"].as_str().unwrap_or_default();
        if looks(message) {
            asked = shown.len().checked_sub(1);
            for call in calls_of(message) {
                let result = messages
                    .iter()
                    .find(|other| other["tool_call_id"] == call.id.as_str());
                let text = result.map(text_of).unwrap_or_default();
                let name = match (
                    call.arguments["path"].as_str(),
                    call.arguments["code"].as_str(),
                ) {
                    (Some(path), _) => path.to_owned(),
                    (_, Some(code)) if !code.contains("read(") => {
                        format!("The program `{code}` prints")
                    }
                    _ => "From the files".to_owned(),
                };
                found.push_str(&format!("{name}:\n```\n{}\n```\n\n", text.trim_end()));
            }
        } else if !id.starts_with(first::LOOK) {
            shown.push(message.clone());
        }
        if let Some(request) = asked.take() {
            let found = std::mem::take(&mut found);
            match &mut shown[request]["content"] {
                Value::String(text) => text.insert_str(0, &found),
                Value::Array(parts) => parts.insert(0, json!({"type": "text", "text": found})),
                _ => {}
            }
        }
    }
    shown
}

/// Take the system message out of the conversation: the wishes of the user.
fn own_instructions(messages: &mut Vec<Value>) -> String {
    let mut own = Vec::new();
    messages.retain(|message| {
        let system = matches!(message["role"].as_str(), Some("system" | "developer"));
        if system {
            own.push(text_of(message));
        }
        !system
    });
    own.join("\n\n")
}

/// A new request that names files of the folder is about them.
fn note_files(tools: &Toolbox, messages: &mut [Value]) {
    let (Some(folder), Some(message)) = (&tools.folder, messages.last_mut()) else {
        return;
    };
    let new = message["role"] == "user" && message.get("note").is_none();
    if !new || message["files"].is_array() {
        return;
    }
    let mut names = check::file_names(&text_of(message));
    names.retain(|name| folder.place(name).is_ok_and(|place| place.is_file()));
    names.dedup();
    if !names.is_empty() {
        message["files"] = names.into();
    }
}

/// Tell the model at the beginning of a conversation what is known about the project.
fn brief(model: &dyn Model, tools: &Toolbox, messages: &mut [Value], user: &mut dyn User) {
    let Some(project) = &tools.project else {
        return;
    };
    let first = messages
        .iter()
        .filter(|message| is_request(message))
        .count()
        == 1;
    if !first || model.is_small() || model.context() < 2 * ROOM_FOR_ALL {
        return;
    }
    let Some(request) = messages.last_mut().filter(|message| is_request(message)) else {
        return;
    };
    if request.get("project").is_some() {
        return;
    }
    // About a tenth of the context, in characters.
    let most = (model.context() * 3 / 10).min(6000);
    let known = project.briefing(&text_of(request), most);
    if !known.trim().is_empty() {
        user.on(Event::Project(&known));
        request["project"] = known.into();
    }
}

fn pick_skill(tools: &Toolbox, messages: &mut [Value], user: &mut dyn User) {
    let Some(message) = messages.last_mut() else {
        return;
    };
    let new = message["role"] == "user" && message.get("note").is_none();
    if !new || message.get("skill").is_some() {
        return;
    }
    let pictures = message["content"]
        .as_array()
        .is_some_and(|parts| parts.iter().any(|part| part["type"] == "image_url"));
    let files = message["files"].as_array().into_iter().flatten();
    let has = |endings: &[&str]| {
        let mut names = files.clone().filter_map(Value::as_str);
        names.any(|name| {
            endings
                .iter()
                .any(|ending| name.to_lowercase().ends_with(ending))
        })
    };
    // What the files are says more than a single word of the request.
    let by_files = if has(&[".csv", ".tsv"]) {
        tools.skills.get("data-analysis")
    } else if has(&[".txt", ".md", ".pdf", ".log"]) {
        tools.skills.get("documents")
    } else {
        None
    };
    let skill = by_files.or_else(|| tools.skills.pick(&text_of(message), pictures));
    if let Some(skill) = skill {
        message["skill"] = skill.name.clone().into();
        user.on(Event::Skill(&skill.name));
    }
}

fn push(messages: &mut Vec<Value>, message: Value, user: &mut dyn User) {
    user.on(Event::Message(&message));
    messages.push(message);
}

fn answer(messages: &mut Vec<Value>, call: &Call, outcome: &Outcome, user: &mut dyn User) {
    user.on(Event::Result(call, outcome));
    let mut message = json!({
        "role": "tool",
        "tool_call_id": call.id,
        "name": call.name,
        "content": outcome.text,
    });
    if !outcome.ok {
        message["failed"] = true.into();
    }
    push(messages, message, user);
    if !outcome.images.is_empty() {
        // Templates have a place for pictures only in messages of the user.
        let images = outcome.images.iter();
        let mut parts: Vec<Value> = images
            .map(|image| json!({"type": "image_url", "image_url": {"url": image}}))
            .collect();
        let text = format!("[Picture from {}]", call.name);
        parts.push(json!({"type": "text", "text": text}));
        push(
            messages,
            json!({"role": "user", "content": parts, "note": true}),
            user,
        );
    }
}

fn reply_message(text: &str, thoughts: &str, calls: &[(Call, Option<String>)]) -> Value {
    let mut message = json!({"role": "assistant", "content": text});
    if !thoughts.trim().is_empty() {
        message["reasoning_content"] = thoughts.trim().into();
    }
    if !calls.is_empty() {
        let calls = calls.iter().map(|(call, _)| {
            json!({
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments.to_string()},
            })
        });
        message["tool_calls"] = calls.collect();
    }
    message
}

/// The call as the tool box understands it, or what is wrong with it.
fn understand(tools: &Toolbox, mut call: Call) -> (Call, Option<String>) {
    if let Value::String(text) = &call.arguments {
        let single = || json!({"input": text});
        call.arguments = repair::lenient(text).unwrap_or_else(single);
    }
    match tools.understand(&call.name, &call.arguments) {
        Ok((name, arguments)) => {
            call.name = name;
            call.arguments = arguments;
            (call, None)
        }
        Err(problem) => (call, Some(problem)),
    }
}

/// The calls of an assistant message.
pub(crate) fn calls_of(message: &Value) -> impl Iterator<Item = Call> + '_ {
    let calls = message["tool_calls"].as_array().into_iter().flatten();
    calls.map(|call| {
        let arguments = &call["function"]["arguments"];
        Call {
            id: call["id"].as_str().unwrap_or_default().to_owned(),
            name: call["function"]["name"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            arguments: match arguments {
                Value::String(text) => repair::lenient(text).unwrap_or(Value::Null),
                other => other.clone(),
            },
        }
    })
}

/// The first call of the last reply that has no result.
fn pending(messages: &[Value]) -> Option<Call> {
    let at = messages
        .iter()
        .rposition(|message| message["role"] == "assistant")?;
    let answered = |call: &Call| {
        let after = messages[at + 1..].iter();
        after
            .clone()
            .any(|message| message["tool_call_id"] == call.id.as_str())
    };
    // A new request of the user ends what was open.
    let superseded = messages[at + 1..]
        .iter()
        .any(|message| message["role"] == "user" && message.get("note").is_none());
    if superseded {
        return None;
    }
    calls_of(&messages[at]).find(|call| !answered(call))
}

/// The messages since the last request.
fn turn(messages: &[Value]) -> &[Value] {
    let request = messages
        .iter()
        .rposition(|message| message["role"] == "user" && message.get("note").is_none());
    &messages[request.map_or(0, |at| at + 1)..]
}

fn steps(messages: &[Value]) -> usize {
    let turn = turn(messages).iter();
    turn.filter(|message| message.get("tool_calls").is_some())
        .count()
}

/// The result of the same call before, if nothing has changed since.
fn repeated(messages: &[Value], call: &Call) -> Option<String> {
    let mut same = None;
    for earlier in turn(messages).iter().flat_map(calls_of) {
        let changes = matches!(
            earlier.name.as_str(),
            "write_file" | "edit_file" | "run_command" | "make_image"
        );
        if earlier.id == call.id {
            break;
        }
        if earlier.name == call.name && earlier.arguments == call.arguments {
            same = same.or(Some(earlier.id));
        } else if changes {
            same = None;
        }
    }
    let id = same.filter(|_| call.name != "run_command")?;
    let result = messages
        .iter()
        .find(|message| message["tool_call_id"] == id.as_str());
    Some(result.map(text_of).unwrap_or_default())
}

/// The same part of a file was read before, and it is long enough to be worth a hint.
fn was_read(messages: &[Value], call: &Call, outcome: &Outcome) -> bool {
    let mut results = messages.iter().filter(|message| message["role"] == "tool");
    call.name == "read_file"
        && outcome.ok
        && outcome.text.len() > 400
        && results.any(|message| message["content"] == outcome.text.as_str())
}

/// A program only shows again what the harness has shown of a file, or another search finds
/// the same passages.
fn shows_nothing_new(messages: &[Value], call: &Call, outcome: &Outcome) -> bool {
    let results = turn(messages).iter().filter(|message| {
        let id = message["tool_call_id"].as_str();
        let look = id.is_some_and(|id| id.starts_with(first::LOOK));
        message["name"] == call.name.as_str() && (look || call.name == "search_files")
    });
    let mut results = results.map(text_of);
    matches!(call.name.as_str(), "run_code" | "search_files")
        && !call.id.starts_with(first::LOOK)
        && results.any(|result| result.trim() == outcome.text.trim())
}

/// The tools that a request needs, by its skill and files.
fn needed_tools(tools: &Toolbox, messages: &[Value]) -> Vec<String> {
    let mut needed: Vec<String> = Vec::new();
    // Earlier work of the conversation may go on.
    for message in messages.iter().filter(|message| message["role"] == "user") {
        let skill = message["skill"]
            .as_str()
            .and_then(|name| tools.skills.get(name));
        needed.extend(skill.into_iter().flat_map(|skill| skill.tools.clone()));
        if message["files"].is_array() {
            needed.extend(["read_file", "search_files"].map(str::to_owned));
        }
    }
    let text = request(messages).map(text_of).unwrap_or_default();
    let lower = text.to_lowercase();
    let words = [" file", "folder", "save ", "datei", "फ़ाइल"];
    if words.iter().any(|word| lower.contains(word)) || !check::file_names(&text).is_empty() {
        let files = [
            "list_files",
            "read_file",
            "search_files",
            "write_file",
            "edit_file",
        ];
        needed.extend(files.map(str::to_owned));
    }
    let skill = request(messages).is_some_and(|request| request["skill"].is_string());
    if tools.web.is_some() && !skill {
        needed.extend(["web_search", "read_page"].map(str::to_owned));
    }
    needed
}

/// The model does not get on: three calls in a row were repetitions, or six have failed.
fn stuck(messages: &[Value]) -> bool {
    let results = turn(messages).iter().rev();
    let results = results.filter(|message| message["role"] == "tool");
    let again = |message: &&Value| {
        let text = text_of(message);
        text.starts_with(AGAIN) || text == SEEN
    };
    let failed = |message: &&Value| message.get("failed").is_some();
    results.clone().take(3).filter(again).count() == 3
        || results.take(6).filter(failed).count() == 6
}

/// The answer leaves out a step that belongs to the work.
fn unfinished(tools: &Toolbox, messages: &[Value], text: &str) -> Option<String> {
    if tools.page {
        let mut changed = None;
        for call in turn(messages).iter().flat_map(calls_of) {
            let path = call.arguments["path"].as_str().unwrap_or_default();
            let page = [".html", ".htm", ".svg"]
                .iter()
                .any(|ending| path.ends_with(ending));
            match call.name.as_str() {
                "write_file" | "edit_file" if page => changed = Some(path.to_owned()),
                "show_page" => changed = None,
                _ => {}
            }
        }
        if let Some(path) = changed {
            return Some(format!(
                "[You have not looked at {path} since you changed it. Call show_page for it and \
                 correct what it reports.]"
            ));
        }
    }
    // The programs of the model are not part of what the user reads.
    let coding = request(messages).is_some_and(|request| request["skill"] == "coding");
    let wrote = |names: &[&str]| {
        let mut calls = turn(messages).iter().flat_map(calls_of);
        calls.any(|call| names.contains(&call.name.as_str()))
    };
    if coding
        && !text.contains("```")
        && wrote(&["run_code"])
        && !wrote(&["write_file", "edit_file"])
    {
        return Some(
            "[The user does not see your programs, only your answer. If they asked for code, write \
             the answer again with the complete code in it.]"
                .to_owned(),
        );
    }
    // Small models announce what they do next and stop.
    let line = text
        .lines()
        .last()
        .unwrap_or_default()
        .trim()
        .to_lowercase();
    let begins = [
        "let me ",
        "i will now",
        "i'll now",
        "now i will",
        "now i'll",
        "next, i",
    ];
    let announces = begins.iter().any(|begin| line.starts_with(begin)) && line.len() < 200;
    let open = line.ends_with(':') && text.len() < 400;
    (announces || open).then(|| {
        "[You said what you will do, but did not do it. Do it now with the tools, or give the \
         answer.]"
            .to_owned()
    })
}

/// Make a conversation shorter, the more the higher `tight` is: first old results of
/// tools, then thoughts and pictures, then old turns.
fn fit(mut messages: Vec<Value>, tight: usize) -> Vec<Value> {
    if tight == 0 {
        return messages;
    }
    let most = [0, 1500, 400, 200, 100][tight];
    let kept = [0, 2, 1, 1, 1][tight];
    let request = messages.len() - turn(&messages).len();
    let results: Vec<usize> = (0..messages.len())
        .filter(|&at| messages[at]["role"] == "tool")
        .collect();
    let old = results.len().saturating_sub(kept);
    for &at in &results[..old] {
        let text = shorten(&text_of(&messages[at]), most);
        messages[at]["content"] = text.into();
    }
    if tight >= 2 {
        for message in &mut messages {
            if let Some(fields) = message.as_object_mut() {
                fields.remove("reasoning_content");
            }
            shorten_calls(message, most);
        }
        let pictures: Vec<usize> = (0..messages.len())
            .filter(|&at| messages[at]["content"].is_array())
            .collect();
        for &at in &pictures[..pictures.len().saturating_sub(1)] {
            messages[at]["content"] = text_of(&messages[at]).into();
        }
    }
    if tight >= 3 {
        for &at in &results[old..] {
            let text = shorten(&text_of(&messages[at]), 6000 / (tight - 2));
            messages[at]["content"] = text.into();
        }
        // From the request on, with a note that something came before.
        let start = request.saturating_sub(1);
        if start > 0 {
            messages.drain(..start);
            let note = "[The conversation before this was left out, because it is too long.]\n\n";
            let content = &mut messages[0]["content"];
            match content {
                Value::String(text) => text.insert_str(0, note),
                Value::Array(parts) => parts.insert(0, json!({"type": "text", "text": note})),
                _ => {}
            }
        }
    }
    messages
}

/// Leave out the middle of long arguments, e.g. of files that were written.
fn shorten_calls(message: &mut Value, most: usize) {
    let calls = message["tool_calls"].as_array_mut();
    for call in calls.into_iter().flatten() {
        let arguments = call["function"]["arguments"]
            .as_str()
            .and_then(repair::lenient);
        let Some(Value::Object(mut arguments)) = arguments else {
            continue;
        };
        for value in arguments.values_mut() {
            if let Value::String(text) = value {
                *text = shorten(text, most);
            }
        }
        call["function"]["arguments"] = Value::Object(arguments).to_string().into();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::code::Sandbox;
    use crate::tools::files::tests::Temporary;
    use std::sync::Mutex;

    /// A model that says what the test wants, and what it was asked.
    struct Script {
        replies: Mutex<Vec<Result<Reply, ModelError>>>,
        asked: Mutex<Vec<Vec<Value>>>,
        context: usize,
    }

    impl Script {
        fn new(replies: Vec<Reply>) -> Self {
            let replies = replies.into_iter().rev().map(Ok).collect();
            Self {
                replies: Mutex::new(replies),
                asked: Mutex::default(),
                context: 8192,
            }
        }
    }

    impl Model for Script {
        fn ask(&self, ask: &Ask, on: &mut dyn FnMut(Piece)) -> Result<Reply, ModelError> {
            self.asked.lock().unwrap().push(ask.messages.to_vec());
            let reply = self
                .replies
                .lock()
                .unwrap()
                .pop()
                .expect("no more replies")?;
            on(Piece::Text(&reply.text));
            Ok(reply)
        }

        fn context(&self) -> usize {
            self.context
        }
    }

    #[derive(Default)]
    struct Someone {
        results: Vec<String>,
        agrees: Option<bool>,
    }

    impl User for Someone {
        fn on(&mut self, event: Event) {
            if let Event::Result(_, outcome) = event {
                self.results.push(outcome.text.clone());
            }
        }

        fn permit(&mut self, _: &Call) -> Decision {
            match self.agrees {
                Some(true) => Decision::Yes,
                Some(false) => Decision::No,
                None => Decision::Later,
            }
        }
    }

    fn says(text: &str) -> Reply {
        Reply {
            text: text.to_owned(),
            ..Reply::default()
        }
    }

    fn calls(name: &str, arguments: Value) -> Reply {
        thread_local!(static NEXT: Mutex<usize> = const { Mutex::new(0) });
        let id = NEXT.with(|next| {
            let mut next = next.lock().unwrap();
            *next += 1;
            format!("c{next}")
        });
        Reply {
            calls: vec![Call {
                id,
                name: name.to_owned(),
                arguments,
            }],
            ..Reply::default()
        }
    }

    fn asks(text: &str) -> Vec<Value> {
        vec![json!({"role": "user", "content": text})]
    }

    fn work(
        script: &Script,
        tools: &Toolbox,
        messages: &mut Vec<Value>,
        user: &mut Someone,
    ) -> Finished {
        run(script, tools, messages, &Options::default(), user).unwrap()
    }

    #[test]
    fn tools_are_used_until_the_answer() {
        let script = Script::new(vec![
            calls("python", json!("print(6 * 7)")),
            says("{\"name\": \"run_code\", \"arguments\": {\"code\": \"print(42 + 1)\"}}"),
            calls("fly", json!({})),
            says("It is 42."),
        ]);
        let tools = Toolbox::new(Sandbox::Here);
        let mut messages = asks("What is six times seven?");
        let mut user = Someone::default();
        let finished = work(&script, &tools, &mut messages, &mut user);
        assert_eq!(
            (finished.end, finished.text.as_str()),
            (End::Done, "It is 42.")
        );
        assert_eq!(user.results[..2], ["42\n", "43\n"]);
        assert!(user.results[2].contains("There is no tool 'fly'"));
        let roles: Vec<_> = messages
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(
            roles.join(" "),
            "user assistant tool assistant tool assistant tool assistant"
        );
        assert_eq!(messages[1]["tool_calls"][0]["function"]["name"], "run_code");
    }

    #[test]
    fn an_answer_without_support_is_corrected() {
        let request = "What is 3847 * 2938?";
        let script = Script::new(vec![
            says("It is 11,302,480."),
            calls("run_code", json!({"code": "print(3847 * 2938)"})),
            says("It is 11,302,486."),
        ]);
        let tools = Toolbox::new(Sandbox::Here);
        let finished = work(&script, &tools, &mut asks(request), &mut Someone::default());
        assert_eq!(finished.text, "It is 11,302,486.");
        assert!(finished.doubts.is_empty());

        // One that insists is shown with the doubt.
        let script = Script::new(vec![says("11,302,480."), says("11,302,480!")]);
        let finished = work(&script, &tools, &mut asks(request), &mut Someone::default());
        assert_eq!(finished.doubts.len(), 1);
    }

    fn with_skills() -> Toolbox {
        Toolbox {
            skills: crate::Skills::own(|_| true),
            ..Toolbox::new(Sandbox::Here)
        }
    }

    #[test]
    fn an_answer_from_memory_is_hidden_when_a_program_is_asked_for() {
        let request =
            "A shop sells 14 lamps for 35 euros each and 7 for 28 euros. How much is that?";
        let script = Script::new(vec![
            says("That is 700 euros."),
            says("```js\nprint(14 * 35 + 7 * 28)\n```"),
            says("That is 686 euros."),
        ]);
        let mut messages = asks(request);
        let options = Options {
            opinions: false,
            ..Options::default()
        };
        let mut user = Someone::default();
        let finished = run(&script, &with_skills(), &mut messages, &options, &mut user).unwrap();
        assert_eq!(finished.text, "That is 686 euros.");
        assert_eq!(user.results, ["686\n"]);
        let asked = script.asked.lock().unwrap();
        let texts = |at: usize| asked[at].iter().map(text_of).collect::<Vec<_>>().join("\n");
        assert!(!texts(1).contains("700") && texts(1).contains("Do not do this in your head"));
        assert!(!texts(2).contains("700") && !texts(2).contains("Do not do this"));
        // The conversation itself keeps all.
        assert!(messages
            .iter()
            .any(|message| text_of(message).contains("700")));
    }

    #[test]
    fn two_other_ways_outvote_an_answer() {
        let request =
            "Goran is a girl and has 2 brothers. Each of her 2 brothers has 3 sisters. How many \
                       children are there?";
        let program = |sum: &str| calls("run_code", json!({"code": format!("print({sum})")}));
        let script = Script::new(vec![
            program("1 + 2 + 3"),
            says("There are 6 children."),
            says("3 sisters and 2 brothers.\nAnswer: 5"),
            program("2 + 3"),
            says("Answer: 5"),
            says("There are 5 children: 3 girls and 2 boys."),
        ]);
        let mut messages = asks(request);
        let finished = work(
            &script,
            &with_skills(),
            &mut messages,
            &mut Someone::default(),
        );
        assert_eq!(finished.text, "There are 5 children: 3 girls and 2 boys.");
        assert!(
            finished.confirmed && finished.doubts.is_empty(),
            "{:?}",
            finished.doubts
        );
        let asked = script.asked.lock().unwrap();
        let last = asked.last().unwrap();
        assert!(!last
            .iter()
            .any(|message| text_of(message).contains("6 children")));
        assert!(text_of(last.last().unwrap()).contains("both gave: 5"));

        // Agreement needs no more than one other way.
        let script = Script::new(vec![
            program("2 + 3"),
            says("5 children."),
            says("Answer: 5"),
        ]);
        let finished = work(
            &script,
            &with_skills(),
            &mut asks(request),
            &mut Someone::default(),
        );
        assert!(finished.confirmed);
    }

    #[test]
    fn dates_and_letters_are_calculated_before_the_model_begins() {
        let script = Script::new(vec![says("It was a Tuesday.")]);
        let mut messages = asks("Which day of the week was 12 May 2020?");
        let finished = work(
            &script,
            &with_skills(),
            &mut messages,
            &mut Someone::default(),
        );
        assert!(finished.doubts.is_empty(), "{:?}", finished.doubts);
        assert_eq!(text_of(&messages[2]), "Tuesday\n");
    }

    #[test]
    fn a_model_that_repeats_itself_has_to_answer() {
        let again = || calls("run_code", json!({"code": "print(0 + 1)"}));
        let script = Script::new(vec![
            again(),
            again(),
            again(),
            again(),
            again(),
            says("One."),
        ]);
        let tools = Toolbox::new(Sandbox::Here);
        let mut user = Someone::default();
        let finished = work(&script, &tools, &mut asks("One?"), &mut user);
        assert_eq!(finished.text, "One.");
        assert_eq!(user.results.len(), 4);
    }

    #[test]
    fn work_goes_on_after_a_question_to_the_user() {
        let folder = Temporary::new("permission");
        let tools = Toolbox {
            folder: Some(folder.0.clone()),
            own_folder: false,
            page: true,
            ..Toolbox::new(Sandbox::Here)
        };
        let write = json!({"path": "p.html", "content": "<p>Hi"});
        let script = Script::new(vec![
            calls("write_file", write),
            says("Done."),
            calls("show_page", json!({"path": "p.html"})),
            says("It is there."),
        ]);
        let mut messages = asks("Make a page");
        let mut user = Someone::default();
        let finished = work(&script, &tools, &mut messages, &mut user);
        assert!(matches!(finished.end, End::Ask(_, Place::Permission)));
        assert!(folder.0.list().is_empty());
        user.agrees = Some(true);
        // The model has to look at the page before it is done.
        let finished = work(&script, &tools, &mut messages, &mut user);
        let End::Ask(call, Place::Client) = finished.end else {
            panic!("{finished:?}");
        };
        assert_eq!(folder.0.read("p.html").unwrap(), "<p>Hi");
        messages.push(json!({"role": "tool", "tool_call_id": call.id, "content": "No errors."}));
        let finished = work(&script, &tools, &mut messages, &mut user);
        assert_eq!(finished.text, "It is there.");
    }

    #[test]
    fn a_short_context_gets_only_what_the_request_needs() {
        let system = |context| {
            let mut tools = Toolbox::new(Sandbox::Here);
            tools.page = true;
            let mut script = Script::new(vec![says("Hello.")]);
            script.context = context;
            let mut messages = asks("Hello, who are you?");
            work(&script, &tools, &mut messages, &mut Someone::default());
            let asked = script.asked.lock().unwrap();
            let system = &asked[0][0];
            (system["role"] == "system").then(|| system.to_string().len())
        };
        assert!(system(9216).is_some_and(|length| length > 500));
        assert_eq!(system(3072), None);
    }

    #[test]
    fn long_conversations_are_shortened_until_they_fit() {
        let long = "word ".repeat(2000);
        let tools = Toolbox::new(Sandbox::Here);
        let code = json!({"code": format!("print('{long}')")});
        let script = Script::new(vec![calls("run_code", code), says("Read.")]);
        script
            .replies
            .lock()
            .unwrap()
            .insert(1, Err(ModelError::TooLong));
        script
            .replies
            .lock()
            .unwrap()
            .insert(1, Err(ModelError::TooLong));
        script
            .replies
            .lock()
            .unwrap()
            .insert(1, Err(ModelError::TooLong));
        let mut messages = asks("First question");
        messages.push(json!({"role": "assistant", "content": "First answer"}));
        messages.extend(asks("Second question"));
        let finished = work(&script, &tools, &mut messages, &mut Someone::default());
        assert_eq!(finished.text, "Read.");
        let asked = script.asked.lock().unwrap();
        let sizes: Vec<usize> = asked
            .iter()
            .map(|messages| messages.iter().map(|m| m.to_string().len()).sum())
            .collect();
        assert_eq!(asked.len(), 5);
        assert!(sizes[4] < sizes[1] / 2, "{sizes:?}");
        assert!(asked[4][1]["content"]
            .as_str()
            .unwrap()
            .ends_with("Second question"));
        // The conversation itself stays whole.
        assert_eq!(messages[0]["content"], "First question");
    }

    #[test]
    fn a_new_request_ends_what_was_open() {
        let mut messages = asks("Draw");
        let call = calls("show_page", json!({"path": "x"})).calls.remove(0);
        messages.push(reply_message("", "", &[(call, None)]));
        assert!(pending(&messages).is_some());
        messages.extend(asks("Never mind"));
        assert!(pending(&messages).is_none());
    }
}
