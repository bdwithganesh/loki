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
use crate::pattern::Pattern;
use crate::prompt::{append, expand, instructions, short_instructions, text_of};
use crate::proof;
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
    /// What the user wanted to be remembered, which now belongs to the request.
    Memory(&'a str),
    /// The date, which now belongs to the request.
    Today(&'a str),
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
    // Once there they stay: with other tools the model would have to read everything again.
    tools.helpers &= !model.is_small() && wants_helpers(messages);
    let system = if options.plain {
        tools.only = Some(Vec::new());
        own
    } else if model.is_small() || model.context() < ROOM_FOR_ALL {
        let needed = needed_tools(&tools, messages);
        let any = !needed.is_empty();
        tools.only = Some(needed);
        let request = request(messages).map(text_of).unwrap_or_default();
        if any || first::is_about_today(&first::question(&request)) {
            short_instructions(&tools, &options.today, &own)
        } else {
            own
        }
    } else {
        tell_date(&options.today, messages, user);
        instructions(&tools, &own)
    };
    let tools = &tools;
    let mut work = Work {
        model,
        tools,
        schema: tools.json(),
        system,
        options,
        tight: 0,
    };
    if !options.plain {
        work.look(messages, user);
        work.search_first(messages, user)?;
    }
    // Reminders are limited, so that the work ends.
    let mut finish = usize::from(!options.plain);
    let mut program = 2;
    let mut compare_code = true;
    let mut corrections = 1;
    let mut forms = 4;
    let mut endless = 2;
    let mut settled: Option<String> = None;
    // Once more if the first time has found something: what is corrected may be wrong as well.
    let mut proofread = if options.check && !options.plain && model.is_large() {
        2
    } else {
        0
    };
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
        // What is settled needs no more tools: with them a model goes its old way again.
        let mut reply = work.reply(messages, last || settled.is_some(), user)?;
        let wants_program = !last && !options.plain && wants_program(tools, messages);
        if reply.calls.is_empty() && (wants_program || !last && is_for_loki(tools, &reply.text)) {
            if let Some((before, code)) = first::program_in(&reply.text) {
                reply.text = before;
                reply.calls.push(Call {
                    id: format!("call_{}", messages.len()),
                    name: "run_code".to_owned(),
                    arguments: json!({"code": code}),
                });
            }
        }
        let mut text = reply.text.trim().to_owned();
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
            if open && compare_code && !options.plain && options.check && tools.has("find_code") {
                let unread = check::unread(before, &text, tools);
                if !unread.is_empty() {
                    compare_code = false;
                    let calls = unread.into_iter().enumerate().map(|(at, name)| {
                        let call = Call {
                            id: format!("{}{}_{at}", first::LOOK, before.len()),
                            name: "find_code".to_owned(),
                            arguments: json!({"name": name}),
                        };
                        (call, None)
                    });
                    let calls: Vec<_> = calls.collect();
                    push(messages, note_message(COMPARE.to_owned()), user);
                    push(messages, reply_message("", "", &calls), user);
                    continue;
                }
            }
            if reply.endless && !last && endless > 0 {
                endless -= 1;
                let doubt = "It repeats the same without end".to_owned();
                let mut note = note_message(correction(&text, &[doubt], &[]));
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
                mistakes = form::mistakes(&first::question(&request), &text);
            }
            let left = if doubts.is_empty() {
                &mut forms
            } else {
                &mut corrections
            };
            if (!doubts.is_empty() || !mistakes.is_empty()) && *left > 0 && open {
                *left -= 1;
                let change = if doubts.is_empty() && !model.is_small() {
                    let request = request(before).map(text_of).unwrap_or_default();
                    form::change(&first::question(&request), &text)
                } else {
                    None
                };
                // With the first answer in sight a model repeats it, a small one always.
                let anew = doubts.is_empty() && change.is_none() && (model.is_small() || forms < 3);
                let note = change.unwrap_or_else(|| correction(&text, &doubts, &mistakes));
                let mut note = note_message(note);
                if anew {
                    note["anew"] = true.into();
                }
                push(messages, note, user);
                continue;
            }
            let pace = reply.milliseconds / reply.written.max(1) as f64;
            if proofread > 0 && open && proof::is_worth(&text, pace) {
                proofread -= 1;
                user.on(Event::Checking);
                let wrong = proof::read(model, turn(before), &text, options)?;
                if !wrong.is_empty() {
                    push(messages, note_message(proof::note(&wrong)), user);
                    continue;
                }
                proofread = 0;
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
            let looked_up = turn(before).iter().any(|message| message["role"] == "tool");
            if let Some(result) = settled {
                // Asked without tools, some models say nothing at all.
                if text.is_empty() {
                    let asked = request(before).map(text_of).unwrap_or_default();
                    let form = if asked.contains("Answer:") {
                        "Answer: "
                    } else {
                        ""
                    };
                    text = format!("{form}{result}");
                    if let Some(message) = messages.last_mut() {
                        message["content"] = text.clone().into();
                    }
                    user.on(Event::Text(&text));
                }
                confirmed = opinion::agrees(&text, &result);
                if !confirmed {
                    doubts.push(format!("Two other ways to solve it gave: {result}"));
                }
            }
            doubts.append(&mut mistakes);
            if let (Some(project), true, false) = (&tools.project, tools.is_first, options.plain) {
                // An answer that may be wrong would mislead later conversations.
                let sure = doubts.is_empty() && looked_up;
                project.done(&tools.request, if sure { &text } else { "" });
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
}

/// Seconds that a model may read one result.
const READING: f64 = 5.0;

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

/// Comes with the code of functions that an answer is about.
const COMPARE: &str =
    "[Your answer is about functions whose code you have not read. Read it now, and \
                       compare. If they do not do what you said, search for those that do. Then \
                       write the whole answer again, without mentioning this check.]";

/// Asks for the words of the first search.
const SEARCH: &str = "[First, a search in the code of the project. Which technical terms do \
                      programmers use for what the request describes? Reply with one line: eight to \
                      ten single words that are likely in names and comments of exactly this code, \
                      the most telling first. No call, no explanation. For a request that has \
                      nothing to do with programs, such as a poem or a greeting, reply with: other]";

const UNCHANGED: &str =
    "[This is the same text that you have read further above. It has not changed since.]";

impl Work<'_> {
    /// Characters of a result. A slow model gets on faster with several short ones.
    fn longest(&self) -> usize {
        let read = |pace: f64| (pace * READING * 3.5) as usize;
        let patient = self.model.pace().map_or(10_000, read).clamp(5000, 14_000);
        patient.min(self.model.context().max(1500))
    }

    /// A model without a plan looks up things for ever.
    fn knows_enough(&self, messages: &[Value]) -> bool {
        let (mut count, mut size) = (0, 0);
        for result in lookups(messages) {
            count += 1;
            size += result.len();
        }
        let read = |pace: f64| size as f64 / 3.5 / pace > LOOKING;
        self.tools.project.is_some()
            && count >= FEWEST_LOOKUPS
            && self.model.pace().is_some_and(read)
    }

    /// Make one call. Lookups that were asked for together share what the model reads.
    fn call(&self, messages: &[Value], seen: &[Value], call: &Call) -> Outcome {
        let longest = self.longest();
        let finds = |name: &str| matches!(name, "search_files" | "find_code" | "list_files");
        if self.tools.project.is_none() || !finds(&call.name) {
            return self.tools.run(&call.name, &call.arguments, longest);
        }
        let asked = messages
            .iter()
            .rfind(|message| message["role"] == "assistant");
        let together = asked.into_iter().flat_map(calls_of);
        let together = together.filter(|call| finds(&call.name)).count().max(1);
        let most = (longest * 3 / 2 / together).clamp(longest.min(2500), longest);
        let query = call.arguments["query"].as_str().unwrap_or_default();
        if call.name != "search_files" || Pattern::read(query).is_some() {
            return self.tools.run(&call.name, &call.arguments, most);
        }
        // What was found before makes room for other passages.
        let mut outcome = self.tools.run(&call.name, &call.arguments, most * 2);
        if outcome.ok {
            outcome.text = without_seen(seen, &outcome.text, most);
        }
        outcome
    }

    /// Look at the files of a new request.
    fn look(&self, messages: &mut Vec<Value>, user: &mut dyn User) {
        let new = messages.last().filter(|message| message["role"] == "user");
        let Some(request) = new else { return };
        let calls = first::looks(self.tools, request, self.longest(), messages.len());
        if calls.is_empty() {
            return;
        }
        let calls: Vec<_> = calls.into_iter().map(|call| (call, None)).collect();
        push(messages, reply_message("", "", &calls), user);
    }

    /// Search the project for a new request. Its words are seldom those of the code, but the
    /// model knows what such code is made of.
    fn search_first(
        &self,
        messages: &mut Vec<Value>,
        user: &mut dyn User,
    ) -> Result<(), ModelError> {
        let new = messages.last().filter(|message| is_request(message));
        let project = self
            .tools
            .project
            .as_ref()
            .filter(|project| project.is_code());
        let fits = project.is_some()
            && self.tools.has("search_files")
            && !self.model.is_small()
            && self.model.context() >= ROOM_FOR_ALL;
        // Greetings and thanks are about nothing in the project.
        let topic = |request: &Value| crate::rank::topic(&first::question(&text_of(request))).len();
        if !fits || new.is_none_or(|request| topic(request) < 3) {
            return Ok(());
        }
        let mut asked = self.compose(messages, false).0;
        asked.push(json!({"role": "user", "content": SEARCH}));
        let ask = Ask {
            messages: &asked,
            // The same as always, so that nothing has to be read again.
            tools: Some(&self.schema),
            effort: Some("none"),
            temperature: Some(0.2),
            seed: self.options.seed,
            tokens: 80,
        };
        let reply = match self.model.ask(&ask, &mut |_| {}) {
            Ok(reply) => reply,
            Err(ModelError::Stopped) => return Err(ModelError::Stopped),
            // It can still search by itself.
            Err(_) => return Ok(()),
        };
        user.on(Event::Reply(&reply));
        let Some(terms) = search_words(&reply.text) else {
            return Ok(());
        };
        // The words of the user are searched for as well, and the best of both are shown.
        let asked = request(messages).map(text_of).unwrap_or_default();
        let mut searches = crate::rank::questions(&first::question(&asked), 3);
        searches.push(terms);
        let query = searches.join(" | ");
        let call = Call {
            id: format!("{}{}_search", first::LOOK, messages.len()),
            name: "search_files".to_owned(),
            arguments: json!({"query": query}),
        };
        push(messages, reply_message("", "", &[(call, None)]), user);
        Ok(())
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
                        } else if looks_up(&call.name) && self.knows_enough(messages) {
                            Outcome::bad(format!(
                                "{ENOUGH} Now do what the request asks for, or answer it with what \
                                 you know. Say what you could not find out."
                            ))
                        } else {
                            let mut outcome = if call.name == "delegate" {
                                let (model, options) = (self.model, self.options);
                                helpers::run(
                                    model,
                                    self.tools,
                                    options,
                                    &call,
                                    self.longest(),
                                    user,
                                )
                            } else {
                                self.call(messages, seen, &call)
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
                            if let Some(hint) = enough(messages, &call) {
                                outcome.text.push_str(&hint);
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
        let settled = turn(messages)
            .iter()
            .any(|message| message["settled"] == true);
        if let (true, Some(message)) = (last && !settled, asked.last_mut()) {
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
            // What the harness wants for one reply is no wish of the user.
            let own = |message: &&Value| message["program"] != true && message["anew"] != true;
            let older: Vec<Value> = messages[..cut].iter().filter(own).cloned().collect();
            asked = self.compose(&older, false).0;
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
                .is_some_and(|message| text_of(message).starts_with(AGAIN))
                || repeats_its_answer(messages);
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

fn correction(text: &str, doubts: &[String], mistakes: &[String]) -> String {
    if doubts.is_empty() {
        return format!(
            "[Automatic check of your answer. It found:\n- {}\nWrite the answer again so that it \
             fits the request. Reply with the new answer only.]",
            mistakes.join("\n- ")
        );
    }
    let all: Vec<&str> = doubts.iter().chain(mistakes).map(String::as_str).collect();
    if only_pictures(doubts, text) {
        // Nothing can be found out about them.
        return format!(
            "[Automatic check of your answer. It found:\n- {}\nThere are no such pictures. Write \
             the whole answer again without them, and without mentioning this check.]",
            all.join("\n- ")
        );
    }
    format!(
        "[Automatic check of your answer. It found:\n- {}\nFind out what is right: calculate with \
         run_code, or read the source. If you cannot, leave it out or say plainly that you do not \
         know. Then write the whole answer again, without mentioning this check.]",
        all.join("\n- ")
    )
}

/// All that is doubted are the addresses of pictures in the answer.
fn only_pictures(doubts: &[String], text: &str) -> bool {
    let mut other = String::new();
    let mut rest = text;
    while let Some((before, picture)) = rest.split_once("![") {
        other.push_str(before);
        rest = picture.split_once(')').map_or("", |(_, after)| after);
    }
    other.push_str(rest);
    let made_up = |doubt: &String| {
        let links = doubt.strip_prefix(check::LINKS)?.strip_prefix(": ")?;
        Some(links.split(", ").all(|link| !other.contains(link)))
    };
    doubts.iter().all(|doubt| made_up(doubt) == Some(true))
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

/// The last answer was sent back, and is the same as an earlier one of this turn.
fn repeats_its_answer(messages: &[Value]) -> bool {
    let sent_back = messages.last().is_some_and(|last| last["note"] == true);
    if !sent_back {
        return false;
    }
    let answers = turn(messages)
        .iter()
        .filter(|message| message["role"] == "assistant" && calls_of(message).next().is_none());
    let mut answers = answers.rev().map(text_of);
    let last = answers.next();
    last.is_some_and(|last| !last.is_empty() && answers.any(|answer| answer == last))
}

/// The conversation without the answers that are to be written anew, but with what was
/// wrong about them; and how many there were. An answer from memory goes as well when
/// a program was asked for: a model that sees its answer keeps to it, whatever is calculated.
fn without_failures(messages: &[Value]) -> (Vec<Value>, u64) {
    let start = messages.len() - turn(messages).len();
    let mut kept: Vec<Value> = messages[..start].to_vec();
    let mut count = 0;
    let (mut wrong, mut program) = (Vec::new(), None);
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
            (wrong, program) = (Vec::new(), None);
            match kept.last_mut() {
                Some(request) if request["role"] == "user" => append(
                    &mut request["content"],
                    &format!("\n\n{}", text_of(message)),
                ),
                // Before what was found in the files it would be forgotten.
                _ => kept.push(message.clone()),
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
            wrong.push(message);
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
    if let (false, Some(request)) = (wrong.is_empty(), last) {
        let mut faults: Vec<String> = Vec::new();
        for text in wrong.into_iter().map(text_of) {
            for line in text.lines().filter(|line| line.starts_with("- ")) {
                if !faults.iter().any(|fault| fault == line) {
                    faults.push(line.to_owned());
                }
            }
        }
        let which = match faults.len() {
            1 => "An earlier try had this fault",
            _ => "Earlier tries had these faults",
        };
        let faults = faults.join("\n");
        append(
            &mut request["content"],
            &format!("\n\n[Take care. {which}:\n{faults}]"),
        );
    }
    (kept, count)
}

/// The reply is a program that shows its result with the function of the sandbox, and nothing
/// else. No user wants to see that.
fn is_for_loki(tools: &Toolbox, text: &str) -> bool {
    tools.has("run_code")
        && first::program_in(text)
            .is_some_and(|(before, code)| before.is_empty() && code.contains("print("))
        && text.trim_end().ends_with("```")
        && !text.contains("function print")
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

/// Whether a conversation has a request that helpers may do parts of.
pub fn wants_helpers(messages: &[Value]) -> bool {
    let mut requests = messages.iter().filter(|message| is_request(message));
    requests.any(|request| helpers::may_help(request, &first::question(&text_of(request))))
}

/// Let the model read what new conversations begin with, so that the first answer in one
/// comes sooner: first without helpers, then with them, each if `go_on` agrees. `messages`
/// has the wishes of the user, if there are any.
pub fn read_ahead(
    model: &dyn Model,
    tools: &Toolbox,
    messages: &[Value],
    options: &Options,
    go_on: &dyn Fn(bool) -> bool,
) -> Result<(), ModelError> {
    // Small models get other instructions with each request.
    if options.plain || model.is_small() || model.context() < ROOM_FOR_ALL {
        return Ok(());
    }
    let taught = Taught(model);
    let model: &dyn Model = if model.knows_tools() { model } else { &taught };
    let own = own_instructions(&mut messages.to_vec());
    for helpers in [false, true] {
        if helpers && !tools.helpers || !go_on(helpers) {
            continue;
        }
        let mut tools = tools.clone();
        tools.helpers = helpers;
        let messages = [
            json!({"role": "system", "content": instructions(&tools, &own)}),
            json!({"role": "user", "content": "Hello"}),
        ];
        let ask = Ask {
            messages: &messages,
            tools: Some(&tools.json()),
            effort: options.effort.as_deref(),
            temperature: Some(0.0),
            seed: None,
            tokens: 1,
        };
        model.ask(&ask, &mut |_| ())?;
    }
    Ok(())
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

/// The date goes with the first request, and with the first one after it has changed. In the
/// instructions it would make the model read a long conversation again every day.
fn tell_date(today: &str, messages: &mut [Value], user: &mut dyn User) {
    let told = messages
        .iter()
        .rev()
        .find_map(|message| message["today"].as_str());
    if today.is_empty() || told == Some(today) {
        return;
    }
    let last = messages.iter().rposition(is_request);
    let first = messages.iter().position(is_request);
    // Clients that do not send it back get it at the same place every time.
    let place = if told.is_some() { last } else { first };
    if let Some(at) = place {
        messages[at]["today"] = today.into();
        if place == last {
            user.on(Event::Today(today));
        }
    }
}

/// Tell the model at the beginning of a conversation what is known about the project, and
/// what the user wanted to be remembered.
fn brief(model: &dyn Model, tools: &Toolbox, messages: &mut [Value], user: &mut dyn User) {
    let first = messages
        .iter()
        .filter(|message| is_request(message))
        .count()
        == 1;
    let Some(request) = messages.last_mut().filter(|message| is_request(message)) else {
        return;
    };
    if !first {
        return;
    }
    let text = first::question(&text_of(request));
    let small = model.is_small() || model.context() < 2 * ROOM_FOR_ALL;
    if let Some(notes) = tools
        .notes
        .as_ref()
        .filter(|_| request.get("memory").is_none())
    {
        let most = match (small, &tools.project) {
            (true, _) => 400,
            (false, Some(_)) => 800,
            (false, None) => 3000,
        };
        // Many notes about other things lead a small model astray.
        let known = notes.wishes(&text, most, small);
        if !known.is_empty() {
            user.on(Event::Memory(&known));
            request["memory"] = known.into();
        }
    }
    let Some(project) = tools.project.as_ref().filter(|_| !small) else {
        return;
    };
    if request.get("project").is_some() {
        return;
    }
    // About a tenth of the context, in characters.
    let known = project.briefing(&text, (model.context() * 3 / 10).min(6000));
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
    let skill = by_files.or_else(|| {
        tools
            .skills
            .pick(&first::question(&text_of(message)), pictures)
    });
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
        && results.any(|message| text_of(message).starts_with(&outcome.text))
}

/// The words for a search in a reply, if there are any.
fn search_words(reply: &str) -> Option<String> {
    let line = reply.lines().map(str::trim).find(|line| !line.is_empty())?;
    let parts = line.split(|c: char| !c.is_alphanumeric() && c != '_');
    let mut words: Vec<&str> = parts
        .filter(|word| (2..=40).contains(&word.len()))
        .collect();
    let mut seen = std::collections::HashSet::new();
    words.retain(|word| seen.insert(word.to_lowercase()));
    words.truncate(14);
    let nothing = |word: &&str| ["other", "none"].contains(&word.to_lowercase().as_str());
    let other = words.is_empty() || words.len() < 3 && nothing(&words[0]);
    (!other).then(|| words.join(" "))
}

/// Passages of a search without those that an earlier one has shown, up to `most` characters.
fn without_seen(seen: &[Value], found: &str, most: usize) -> String {
    let earlier: Vec<String> = seen
        .iter()
        .filter(|message| message["role"] == "tool" && message["name"] == "search_files")
        .map(text_of)
        .collect();
    let (mut text, mut before) = (String::new(), Vec::new());
    for passage in found.split("\n\n") {
        let head = passage.lines().next().unwrap_or_default();
        if earlier.iter().any(|earlier| earlier.contains(passage)) {
            before.push(head.trim_end_matches(':'));
        } else if text.is_empty() || text.len() + passage.len() <= most {
            text.push_str(passage);
            text.push_str("\n\n");
        }
    }
    if !before.is_empty() {
        let before = before.join("\n");
        text.push_str(&format!("Shown to you by an earlier search:\n{before}"));
    }
    text.trim_end().to_owned()
}

/// Lookups after which a model is asked whether it knows enough.
const LOOKUPS: usize = 8;
/// As many it always gets, and more until it has read their results for so many seconds.
const FEWEST_LOOKUPS: usize = 12;
const LOOKING: f64 = 60.0;
const ENOUGH: &str = "Not looked up: you have looked up enough.";

fn looks_up(name: &str) -> bool {
    ["read_file", "search_files", "find_code", "list_files"].contains(&name)
}

/// The results of the lookups since the model has done something else.
fn lookups(messages: &[Value]) -> impl Iterator<Item = String> + '_ {
    let results = turn(messages).iter().rev();
    // What a note asks for has to be looked up.
    let results = results.take_while(|message| message.get("note").is_none());
    let results = results.filter(|message| message["role"] == "tool");
    let results = results.take_while(|message| message["name"].as_str().is_some_and(looks_up));
    results
        .map(text_of)
        .filter(|text| !text.starts_with(ENOUGH))
}

/// A hint for a model that looks up one thing after the other and does nothing with it.
fn enough(messages: &[Value], call: &Call) -> Option<String> {
    let asked = messages
        .iter()
        .rfind(|message| message["role"] == "assistant")?;
    // Once for each reply, after the last of its calls.
    if !looks_up(&call.name) || calls_of(asked).last()?.id != call.id {
        return None;
    }
    let count = lookups(messages).count() + 1;
    (count >= LOOKUPS).then(|| {
        format!(
            "\n\n[{count} lookups in a row. If you know enough for the request, do it or answer \
             it now. Otherwise look up only what is still missing.]"
        )
    })
}

/// The last two replies only asked for lookups that they did not get.
fn only_looks(messages: &[Value]) -> bool {
    let turn = turn(messages);
    let replies = turn.iter().enumerate().rev();
    let mut replies = replies.filter(|(_, message)| message["role"] == "assistant");
    let refused = |at: usize, end: usize| {
        let mut results = turn[at..end]
            .iter()
            .filter(|message| message["role"] == "tool")
            .peekable();
        results.peek().is_some() && results.all(|result| text_of(result).starts_with(ENOUGH))
    };
    let (Some((last, _)), Some((before, _))) = (replies.next(), replies.next()) else {
        return false;
    };
    refused(last, turn.len()) && refused(before, last)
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
    let text = first::question(&text);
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
        [AGAIN, SEEN, UNCHANGED]
            .iter()
            .any(|note| text.starts_with(note))
    };
    let failed = |message: &&Value| message.get("failed").is_some();
    results.clone().take(3).filter(again).count() == 3
        || results.clone().take(10).filter(again).count() >= 5
        || only_looks(messages)
        || results
            .filter(|message| !text_of(message).starts_with(ENOUGH))
            .take(6)
            .filter(failed)
            .count()
            == 6
}

/// In the reminder to use a page, which is given once.
const NOBODY: &str = "nobody has used it yet";

/// The answer leaves out a step that belongs to the work.
fn unfinished(tools: &Toolbox, messages: &[Value], text: &str) -> Option<String> {
    if tools.page {
        let mut changed = None;
        let (mut reacts, mut used) = (None, false);
        for call in turn(messages).iter().flat_map(calls_of) {
            let path = call.arguments["path"].as_str().unwrap_or_default();
            let page = [".html", ".htm", ".svg"]
                .iter()
                .any(|ending| path.ends_with(ending));
            match call.name.as_str() {
                "write_file" | "edit_file" if page => {
                    changed = Some(path.to_owned());
                    let content = call.arguments.to_string();
                    let events = [
                        "addEventListener(",
                        "onclick",
                        "oninput",
                        "onsubmit",
                        "onkeydown",
                    ];
                    if events.iter().any(|event| content.contains(event)) {
                        reacts = Some(path.to_owned());
                    }
                }
                "show_page" => {
                    changed = None;
                    let test = call.arguments["test"].as_str();
                    used |= test.is_some_and(|test| !test.trim().is_empty());
                }
                _ => {}
            }
        }
        if let Some(path) = changed {
            return Some(format!(
                "[You have not looked at {path} since you changed it. Call show_page for it and \
                 correct what it reports.]"
            ));
        }
        let told = |message: &Value| text_of(message).contains(NOBODY);
        if let Some(path) = reacts.filter(|_| !used && !turn(messages).iter().any(told)) {
            return Some(format!(
                "[{path} reacts to its user, but {NOBODY}. Call show_page for it with a test that \
                 clicks and types like its user, and prints what the page shows after each step.]"
            ));
        }
    }
    let looked = turn(messages)
        .iter()
        .flat_map(calls_of)
        .any(|call| call.name != "run_code" && call.name != "use_skill");
    if let Some(project) = tools.project.as_ref().filter(|_| !looked) {
        if project.names_in(text) {
            return Some(
                "[You have looked up nothing for this. How the project works has to come from its \
                 code: call search_files with names and words that the code for this probably uses, \
                 read the functions that do it with find_code, then answer. Only if the request is \
                 about earlier work, give the same answer again.]"
                    .to_owned(),
            );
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
        large: bool,
    }

    impl Script {
        fn new(replies: Vec<Reply>) -> Self {
            let replies = replies.into_iter().rev().map(Ok).collect();
            Self {
                replies: Mutex::new(replies),
                asked: Mutex::default(),
                context: 8192,
                large: false,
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

        fn is_large(&self) -> bool {
            self.large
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

        // A model that says nothing after that does not leave the user without the result.
        let mut replies = vec![
            program("1 + 2 + 3"),
            says("Answer: 6"),
            says("3 sisters and 2 brothers.\nAnswer: 5"),
            program("2 + 3"),
            says("Answer: 5"),
        ];
        replies.extend((0..6).map(|_| says("")));
        let mut messages = asks(&format!("{request} End with a line \"Answer: \"."));
        let finished = work(
            &Script::new(replies),
            &with_skills(),
            &mut messages,
            &mut Someone::default(),
        );
        assert_eq!(finished.text, "Answer: 5");
        assert_eq!(messages.last().unwrap()["content"], "Answer: 5");
    }

    #[test]
    fn a_settled_result_comes_after_the_files() {
        let call = |id: &str| {
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": id, "function":
                {"name": "run_code", "arguments": "{}"}}]})
        };
        let result = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": "80 rows"});
        let look = format!("{}1", first::LOOK);
        let messages = [
            json!({"role": "user", "content": "How many chairs?", "files": ["orders.csv"]}),
            call(&look),
            result(&look),
            call("c1"),
            result("c1"),
            json!({"role": "assistant", "content": "15"}),
            opinion::note("6"),
        ];
        let (kept, _) = without_failures(&messages);
        assert_eq!(kept.len(), 4);
        assert_eq!(kept[0]["content"], "How many chairs?");
        assert!(text_of(&kept[3]).contains("both gave: 6"));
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
    fn a_new_request_in_a_project_begins_with_a_search() {
        let folder = crate::tools::files::tests::Temporary::new("first-search");
        let code = "/// The adapter that is used.\npub fn pick_adapter() {}\n";
        folder.0.write("src/gpu.rs", code).unwrap();
        let project = crate::project::Project::of(folder.0.root(), None);
        let tools = Toolbox {
            folder: Some(folder.0.clone()),
            project: Some(project),
            is_first: true,
            ..with_skills()
        };
        let request = "Where is it decided which graphics card is used?";
        let answer = "`pick_adapter` in `src/gpu.rs:2` decides it.";
        let script = Script::new(vec![
            says("adapter, device, select, adapter\nand more"),
            says(answer),
        ]);
        let mut messages = asks(request);
        let mut user = Someone::default();
        let finished = work(&script, &tools, &mut messages, &mut user);
        assert_eq!(finished.text, answer);
        assert!(finished.doubts.is_empty(), "{:?}", finished.doubts);
        let call = messages.iter().flat_map(calls_of).next().unwrap();
        assert_eq!(
            call.arguments["query"],
            "decided graphics card | adapter device select"
        );
        assert!(
            user.results[0].contains("src/gpu.rs:2"),
            "{:?}",
            user.results
        );

        // One about something else is answered at once.
        let script = Script::new(vec![says("other"), says("The sea is wide.")]);
        let mut messages = asks("Write a short poem about the sea in the evening.");
        work(&script, &tools, &mut messages, &mut Someone::default());
        assert_eq!(messages.iter().flat_map(calls_of).count(), 0);
    }

    #[test]
    fn a_new_day_and_other_work_leave_what_was_read_as_it_is() {
        let tools = Toolbox {
            helpers: true,
            ..with_skills()
        };
        let ask = |messages: &mut Vec<Value>, today: &str| {
            let script = Script::new(vec![says("So it is.")]);
            let options = Options {
                today: today.to_owned(),
                ..Options::default()
            };
            run(&script, &tools, messages, &options, &mut Someone::default()).unwrap();
            let asked = script.asked.lock().unwrap();
            asked[0].clone()
        };
        let mut messages = asks("Compare tea and coffee, water and milk.");
        let first = ask(&mut messages, "Friday, 25 December 2026");
        assert!(!text_of(&first[0]).contains("December"));
        assert!(text_of(&first[1]).starts_with("[Today is Friday, 25 December 2026.]"));
        messages.push(json!({"role": "user", "content": "Thanks, and good night!"}));
        let same_day = ask(&mut messages, "Friday, 25 December 2026");
        messages.push(json!({"role": "user", "content": "Good morning!"}));
        let next_day = ask(&mut messages, "Saturday, 26 December 2026");
        for later in [&same_day, &next_day] {
            assert_eq!(later[..first.len()], first[..]);
        }
        let last = |asked: &[Value]| text_of(asked.last().unwrap());
        assert!(!last(&same_day).contains("Today is"));
        assert!(last(&next_day).starts_with("[Today is Saturday"));
    }

    #[test]
    fn a_long_conversation_goes_on_with_a_summary() {
        let long = "All of the apples in the garden are red, and nobody knows why. ".repeat(130);
        let mut messages = Vec::new();
        for (request, answer) in [
            (
                "The password of the garden gate is tulip-77. Keep that in mind.",
                "I will.",
            ),
            ("Here is the first report.", &long),
            ("Here is the second report.", &long),
            ("Here is the third report.", &long),
        ] {
            messages.push(json!({"role": "user", "content": request}));
            messages.push(json!({"role": "assistant", "content": answer}));
        }
        let question = json!({"role": "user", "content": "What is the password of the gate?"});
        messages.push(question.clone());
        let before = messages.clone();
        let script = Script::new(vec![
            says("- The password of the garden gate is tulip-77."),
            says("It is tulip-77."),
        ]);
        let finished = work(
            &script,
            &with_skills(),
            &mut messages,
            &mut Someone::default(),
        );
        assert_eq!(finished.text, "It is tulip-77.");
        assert!(finished.doubts.is_empty(), "{:?}", finished.doubts);
        // Nothing is taken away from the conversation itself.
        assert_eq!(messages[..before.len()], before);
        let summary = &messages[before.len()];
        let covers = summary["covers"].as_u64().unwrap() as usize;
        assert!((2..before.len()).contains(&covers), "{covers}");
        let asked = script.asked.lock().unwrap();
        let size = |at: usize| asked[at].iter().map(|m| text_of(m).len()).sum::<usize>();
        assert!(size(1) < size(0) / 2, "{} of {}", size(1), size(0));
        assert!(text_of(&asked[1][1]).contains("tulip-77"));
        let last = text_of(asked[1].last().unwrap());
        assert!(last.contains("What is the password"), "{last}");
        drop(asked);

        // The next request goes on from the summary, without another one.
        messages.push(json!({"role": "user", "content": "Thank you!"}));
        let script = Script::new(vec![says("You are welcome.")]);
        work(
            &script,
            &with_skills(),
            &mut messages,
            &mut Someone::default(),
        );
        let asked = script.asked.lock().unwrap();
        assert!(text_of(&asked[0][1]).contains("tulip-77"));
    }

    #[test]
    fn what_one_chat_noted_the_next_one_knows() {
        let folder = crate::tools::files::tests::Temporary::new("notes");
        let data = folder.0.root().join("data");
        let tools = Toolbox {
            notes: Some(crate::project::Project::notes(&data)),
            ..with_skills()
        };
        let wish = "The user has a dog named Bruno.";
        let script = Script::new(vec![
            calls("remember", json!({"text": wish})),
            says("I will remember that."),
        ]);
        let mut messages = asks("My dog is called Bruno, please remember that.");
        work(&script, &tools, &mut messages, &mut Someone::default());

        // Another chat, and later its second question: what was read stays the same.
        let script = Script {
            context: 16_384,
            ..Script::new(vec![says("Your dog is called Bruno."), says("Yes.")])
        };
        let mut messages = asks("What is my dog called?");
        work(&script, &tools, &mut messages, &mut Someone::default());
        messages.push(json!({"role": "assistant", "content": "Your dog is called Bruno."}));
        messages.push(json!({"role": "user", "content": "Are you sure?"}));
        work(&script, &tools, &mut messages, &mut Someone::default());
        let asked = script.asked.lock().unwrap();
        let first = text_of(&asked[0][1]);
        assert!(first.starts_with("<memory>\nNotes from"), "{first}");
        assert!(first.contains(wish), "{first}");
        assert_eq!(asked[0][1], asked[1][1]);

        // In a short context only what fits the question is worth its room.
        for (question, known) in [
            ("What is my dog called?", true),
            ("What is a volcano?", false),
        ] {
            let script = Script::new(vec![says("So it is.")]);
            work(
                &script,
                &tools,
                &mut asks(question),
                &mut Someone::default(),
            );
            let asked = script.asked.lock().unwrap();
            assert_eq!(asked[0].iter().any(|m| text_of(m).contains(wish)), known);
        }
    }

    #[test]
    fn a_search_shows_what_is_new_and_many_lookups_end_with_a_hint() {
        let seen = [json!({
            "role": "tool", "name": "search_files",
            "content": "a.rs:1-2 function a\n1: fn a() {}\n\nb.rs:4 constant B\n4: const B",
        })];
        let found = "b.rs:4 constant B\n4: const B\n\nc.rs:9 type C\n9: struct C;";
        assert_eq!(
            without_seen(&seen, found, 100),
            "c.rs:9 type C\n9: struct C;\n\nShown to you by an earlier search:\nb.rs:4 constant B"
        );
        assert_eq!(
            without_seen(&[], found, 30),
            "b.rs:4 constant B\n4: const B"
        );

        let mut messages = asks("Where is it?");
        let mut hints = Vec::new();
        for at in 0..LOOKUPS {
            let call = Call {
                id: format!("call_{at}"),
                name: "find_code".to_owned(),
                arguments: json!({"name": format!("name{at}")}),
            };
            messages.push(reply_message("", "", &[(call.clone(), None)]));
            hints.push(enough(&messages, &call).is_some());
            messages.push(json!({"role": "tool", "name": "find_code", "tool_call_id": call.id}));
        }
        assert_eq!(hints.iter().filter(|hint| **hint).count(), 1);
        assert!(hints[LOOKUPS - 1]);

        // Two replies that only ask for more are the end of it, one is not.
        assert_eq!(lookups(&messages).count(), LOOKUPS);
        for at in 0..2 {
            assert!(!stuck(&messages));
            let calls = [1, 2, 3].map(|part| Call {
                id: format!("more_{at}_{part}"),
                name: "find_code".to_owned(),
                arguments: json!({"name": "more"}),
            });
            messages.push(reply_message(
                "",
                "",
                &calls.clone().map(|call| (call, None)),
            ));
            for call in calls {
                answer(
                    &mut messages,
                    &call,
                    &Outcome::bad(ENOUGH),
                    &mut Someone::default(),
                );
            }
        }
        assert!(stuck(&messages));
        assert_eq!(lookups(&messages).count(), LOOKUPS);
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
    fn an_answer_is_repeated_only_right_after_it_was_sent_back() {
        let answer = |text: &str| json!({"role": "assistant", "content": text});
        let note = || note_message("[Automatic check]".to_owned());
        let request = json!({"role": "user", "content": "Write a line."});
        let mut messages = vec![request, answer("a"), note(), answer("b"), note()];
        assert!(!repeats_its_answer(&messages));
        messages.extend([answer("a"), note()]);
        assert!(repeats_its_answer(&messages));
        messages.push(json!({"role": "tool", "tool_call_id": "1", "content": "7"}));
        assert!(!repeats_its_answer(&messages));
    }

    #[test]
    fn made_up_pictures_are_left_out() {
        let doubts = [format!("{}: https://a.org/bee.jpg", check::LINKS)];
        let picture = "![a bee](https://a.org/bee.jpg)";
        assert!(only_pictures(&doubts, &format!("{picture}\n\n| Bee |")));
        assert!(!only_pictures(
            &doubts,
            "See https://a.org/bee.jpg for more."
        ));
        let both = format!("{picture} from https://a.org/bee.jpg");
        assert!(!only_pictures(&doubts, &both));
        let other = [doubts[0].clone(), "Numbers: 7".to_owned()];
        assert!(!only_pictures(&other, picture));
    }

    #[test]
    fn a_page_that_reacts_is_used_once_before_it_is_done() {
        let tools = Toolbox {
            page: true,
            ..Toolbox::new(Sandbox::Here)
        };
        let page = |content: &str| json!({"path": "p.html", "content": content});
        let shown = |test: Value| ("show_page", json!({"path": "p.html", "test": test}));
        let open = |did: &[(&str, Value)]| {
            let mut messages = asks("Make a page");
            for (name, arguments) in did {
                let call = calls(name, arguments.clone()).calls.remove(0);
                messages.push(reply_message("", "", &[(call, None)]));
            }
            messages
        };
        let button = page("<button onclick='add()'>");
        let without = open(&[("write_file", button.clone()), shown(Value::Null)]);
        let note = unfinished(&tools, &without, "Done.").unwrap();
        assert!(note.contains(NOBODY), "{note}");
        // Not said again, whatever the model does then.
        let mut reminded = without.clone();
        reminded.push(note_message(note));
        assert_eq!(unfinished(&tools, &reminded, "Done."), None);
        let test = json!("document.querySelector('button').click()");
        let with = open(&[("write_file", button), shown(test)]);
        assert_eq!(unfinished(&tools, &with, "Done."), None);
        let still = open(&[("write_file", page("<p>Hi")), shown(Value::Null)]);
        assert_eq!(unfinished(&tools, &still, "Done."), None);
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
    fn sentences_that_a_table_contradicts_are_written_again() {
        let tools = Toolbox::new(Sandbox::Here);
        let table = "| Item | Sep | Oct |\n|---|---|---|\n| Rye | 10 | 12 |\n| Bun | 9 | 13 |\n\n";
        let answer = |end: &str| {
            format!("{table}Bun grew most, from 9 to 13, and sold more than rye in {end} of this year already.")
        };
        for large in [true, false] {
            let mut script = Script::new(vec![
                says(&answer("September")),
                says("| Words | Numbers | Verdict |\n|---|---|---|\n| \"in September\" | 9, 10 | wrong: in October |"),
                says(&answer("October")),
                says("| Words | Numbers | Verdict |\n|---|---|---|\n| \"in October\" | 13, 12 | fits |"),
            ]);
            script.large = large;
            let mut messages = asks(&format!("What stands out here?\n\n{table}"));
            let finished = work(&script, &tools, &mut messages, &mut Someone::default());
            let right = if large { "October" } else { "September" };
            assert_eq!(finished.text, answer(right));
            assert!(finished.doubts.is_empty(), "{:?}", finished.doubts);
        }
    }

    #[test]
    fn what_is_read_ahead_is_what_new_conversations_begin_with() {
        let mut tools = Toolbox::new(Sandbox::Here);
        (tools.page, tools.helpers) = (true, true);
        let wishes = json!({"role": "system", "content": "Answer in verse."});
        let ahead = Script::new(vec![says(""), says("")]);
        let options = Options::default();
        let given = [wishes.clone()];
        read_ahead(&ahead, &tools, &given, &options, &|_| true).unwrap();
        let ahead = ahead.asked.into_inner().unwrap();
        assert_eq!(ahead.len(), 2);
        for (at, request) in ["Who are you?", "Compare all of them"].iter().enumerate() {
            let script = Script::new(vec![says("I am Loki."), says("I am Loki.")]);
            let mut messages = asks(request);
            messages.insert(0, wishes.clone());
            assert_eq!(wants_helpers(&messages), at == 1);
            work(&script, &tools, &mut messages, &mut Someone::default());
            assert_eq!(script.asked.lock().unwrap()[0][0], ahead[at][0]);
        }
        let none = Script::new(Vec::new());
        read_ahead(&none, &tools, &given, &options, &|_| false).unwrap();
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
