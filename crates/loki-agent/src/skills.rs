//! Skills: instructions for one kind of work each, in the open format of a folder with a
//! `SKILL.md`, whose head gives a name and a description.

use std::path::Path;

use crate::rank;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub body: String,
    /// Words of a request that is about this work. Without them, those of the description
    /// decide.
    about: Vec<Vec<String>>,
    /// Words of which one must occur as well, if there are any: to talk about a web page is
    /// not to make one.
    doing: Vec<Vec<String>>,
    /// Tools without which the skill is of no use.
    needs: Vec<String>,
    /// The tool that such work begins with. The harness insists on it.
    pub(crate) first: String,
    /// Phrases of requests that are about something else.
    unless: Vec<String>,
    /// All tools that such work needs, for small models that get no others.
    pub(crate) tools: Vec<String>,
    /// The work has no single right result: the model may choose its words freely.
    pub(crate) free: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Skills(Vec<Skill>);

const OWN: [&str; 12] = [
    include_str!("../skills/web-design.md"),
    include_str!("../skills/web-app.md"),
    include_str!("../skills/coding.md"),
    include_str!("../skills/data-analysis.md"),
    include_str!("../skills/letters.md"),
    include_str!("../skills/math.md"),
    include_str!("../skills/research.md"),
    include_str!("../skills/documents.md"),
    include_str!("../skills/writing.md"),
    include_str!("../skills/image-reading.md"),
    include_str!("../skills/photo-editing.md"),
    include_str!("../skills/video.md"),
];

/// Longest instructions that are given to a model.
const LONGEST: usize = 24_000;

impl Skill {
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.replace("\r\n", "\n");
        let (head, body) = text
            .trim_start()
            .strip_prefix("---\n")?
            .split_once("\n---")?;
        let lines: Vec<&str> = head.lines().collect();
        let field = |name: &str| -> String {
            let at = lines.iter().position(|line| {
                let rest = line.strip_prefix(name);
                rest.is_some_and(|rest| rest.starts_with(':'))
            });
            let Some(at) = at else { return String::new() };
            let first = lines[at][name.len() + 1..].trim();
            // The value may go on in the indented lines that follow.
            let more = lines[at + 1..]
                .iter()
                .take_while(|line| line.starts_with(' '));
            let first = if matches!(first, "|" | ">" | "|-" | ">-") {
                ""
            } else {
                first
            };
            let mut value = first.trim_matches(['"', '\'']).to_owned();
            for line in more {
                value = format!("{value} {}", line.trim());
            }
            value.trim().to_owned()
        };
        let phrases = |name: &str| -> Vec<Vec<String>> {
            let field = field(name);
            let phrases = field.split(',').map(rank::words);
            phrases.filter(|phrase| !phrase.is_empty()).collect()
        };
        let (needs, tools) = (field("needs"), field("tools"));
        let needs = needs.split(',').map(|name| name.trim().to_owned());
        let tools = tools.split(',').map(|name| name.trim().to_owned());
        let skill = Self {
            name: field("name"),
            description: field("description"),
            body: crate::tools::shorten(body.trim(), LONGEST),
            about: phrases("about"),
            doing: phrases("doing"),
            needs: needs.filter(|name| !name.is_empty()).collect(),
            first: field("first"),
            free: field("free") == "yes",
            unless: field("unless")
                .split(',')
                .map(|phrase| phrase.trim().to_lowercase())
                .filter(|phrase| !phrase.is_empty())
                .collect(),
            tools: tools.filter(|name| !name.is_empty()).collect(),
        };
        (!skill.name.is_empty() && !skill.body.is_empty()).then_some(skill)
    }

    /// How well the words of a request fit.
    fn score(&self, words: &[String]) -> f64 {
        let has = |phrase: &Vec<String>| {
            words
                .windows(phrase.len())
                .any(|words| words == &phrase[..])
        };
        if !self.doing.is_empty() && !self.doing.iter().any(has) {
            return 0.0;
        }
        let found = self.about.iter().filter(|phrase| has(phrase));
        found.map(|phrase| phrase.len() as f64).sum()
    }
}

impl Skills {
    /// The skills that Loki brings along, those that `has` the tools they need.
    pub fn own(has: impl Fn(&str) -> bool) -> Self {
        let skills = OWN.iter().filter_map(|text| Skill::parse(text));
        Self(
            skills
                .filter(|skill| skill.needs.iter().all(|tool| has(tool)))
                .collect(),
        )
    }

    /// Leave out the skills of these names.
    pub fn remove(&mut self, names: &[String]) {
        self.0.retain(|skill| !names.contains(&skill.name));
    }

    /// Add the skills in `folder`: `NAME/SKILL.md` or `NAME.md`. A skill replaces one of
    /// the same name.
    pub fn add_folder(&mut self, folder: &Path) {
        let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
        let mut paths: Vec<_> = entries.map(|entry| entry.path()).collect();
        paths.sort();
        for path in paths {
            let file = if path.is_dir() {
                path.join("SKILL.md")
            } else {
                path
            };
            let is_text = file.extension().is_some_and(|ending| ending == "md");
            let text = is_text
                .then(|| std::fs::read_to_string(&file).ok())
                .flatten();
            if let Some(skill) = text.and_then(|text| Skill::parse(&text)) {
                self.0.retain(|known| known.name != skill.name);
                self.0.push(skill);
            }
        }
    }

    pub fn all(&self) -> &[Skill] {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn names(&self) -> String {
        let names: Vec<&str> = self.0.iter().map(|skill| skill.name.as_str()).collect();
        names.join(", ")
    }

    pub fn get(&self, name: &str) -> Option<&Skill> {
        let plain = |name: &str| name.trim().to_lowercase().replace([' ', '_'], "-");
        let name = plain(name);
        self.0.iter().find(|skill| plain(&skill.name) == name)
    }

    /// The skill for a request, if one clearly fits.
    pub fn pick(&self, request: &str, pictures: bool) -> Option<&Skill> {
        let words = rank::words(crate::tools::shorten(request, 4000).as_str());
        let lower = request.to_lowercase();
        let composes = composes(request);
        let marked = self.0.iter().filter(|skill| !skill.about.is_empty());
        let best = marked
            .filter(|skill| pictures || skill.name != "image-reading")
            .filter(|skill| !composes || skill.first != "run_code")
            .filter(|skill| {
                !skill
                    .unless
                    .iter()
                    .any(|phrase| lower.contains(phrase.as_str()))
            })
            .map(|skill| (skill.score(&words), skill))
            .filter(|(score, _)| *score > 0.0)
            // The first one wins a draw.
            .rev()
            .max_by(|(a, _), (b, _)| a.total_cmp(b));
        if let Some((_, skill)) = best {
            return Some(skill);
        }
        // A calculation without any word for it.
        let sign = request.contains(['%', '+', '*', '/', '×', '÷', '=', '^']);
        let numbers = request.split(|c: char| !c.is_ascii_digit() && c != ',' && c != '.');
        if sign
            && numbers
                .filter(|part| part.contains(char::is_numeric))
                .count()
                >= 2
        {
            return self.get("math");
        }
        // Skills of the user have only a description, whose rare words must occur.
        let others: Vec<&Skill> = self
            .0
            .iter()
            .filter(|skill| skill.about.is_empty())
            .collect();
        others.into_iter().find(|skill| {
            let named = rank::words(&skill.name);
            let described: std::collections::HashSet<String> = rank::words(&skill.description)
                .into_iter()
                .filter(|word| word.chars().count() > 4)
                .collect();
            let common = described.iter().filter(|word| words.contains(word)).count();
            words.windows(named.len()).any(|words| words == &named[..]) || common >= 3
        })
    }
}

/// Is something to be written that the request only gives a form for, such as a list in
/// alphabetical order or a word four times? There is nothing to compute in it, and a model that
/// has to write a program for it all the same loses sight of the form.
pub(crate) fn composes(request: &str) -> bool {
    const POLITE: [&str; 9] = [
        "please", "now", "can", "could", "would", "you", "kindly", "ok", "then",
    ];
    const VERBS: [&str; 14] = [
        "write", "give", "name", "list", "make", "create", "compose", "invent", "describe",
        "draft", "suggest", "produce", "generate", "think",
    ];
    const HINDI: [&str; 3] = ["likho", "likhiye", "likhna"];
    /// What makes it a matter of computing or drawing after all.
    const WORK: [&str; 72] = [
        "backward",
        "backwards",
        "reverse",
        "reversed",
        "sort",
        "sorted",
        "count",
        "calculate",
        "compute",
        "solve",
        "convert",
        "add",
        "multiply",
        "multiplied",
        "divide",
        "divided",
        "divisible",
        "subtract",
        "sum",
        "total",
        "average",
        "median",
        "percent",
        "percentage",
        "percentile",
        "prime",
        "primes",
        "factorial",
        "square",
        "squares",
        "cubes",
        "root",
        "remainder",
        "equation",
        "equals",
        "derivative",
        "integral",
        "probability",
        "result",
        "interest",
        "loan",
        "tax",
        "anagram",
        "anagrams",
        "palindrome",
        "vowels",
        "consonants",
        "occur",
        "occurs",
        "weekday",
        "date",
        "dates",
        "chart",
        "graph",
        "plot",
        "spreadsheet",
        "excel",
        "statistics",
        "longest",
        "shortest",
        "remove",
        "removed",
        "replace",
        "replaced",
        "swap",
        "swapped",
        "initials",
        "duplicate",
        "duplicates",
        "unique",
        "missing",
        "middle",
    ];
    const PHRASES: [&str; 9] = [
        "how many",
        "how much",
        "how often",
        "letters in",
        "letters of the word",
        "letters of \"",
        "letters of these",
        "days after",
        "day of the week",
    ];
    let lower = request.to_lowercase();
    // As they are: `rank::words` cuts off endings.
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect();
    let first = words.iter().find(|word| !POLITE.contains(word));
    let writes = first.is_some_and(|word| VERBS.contains(word))
        || words.iter().any(|word| HINDI.contains(word));
    let work = words.iter().find(|word| WORK.contains(word)).copied();
    let work = work.or_else(|| PHRASES.into_iter().find(|phrase| lower.contains(phrase)));
    // Numbers, a list, several lines or the letters of a quoted text are something to compute
    // with.
    let quoted = lower.matches(['"', '“', '”']).count() >= 2;
    let letters = ["letters", "characters", "alphabetical", "alphabetically"];
    let given = quoted && words.iter().any(|word| letters.contains(word))
        || words
            .iter()
            .filter(|word| word.contains(|c: char| c.is_ascii_digit()))
            .count()
            >= 2
        || request.trim().lines().count() > 3
        || request
            .split_once(':')
            .is_some_and(|(_, after)| after.matches(',').count() >= 2);
    writes && work.is_none() && !given
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_form_is_nothing_to_compute() {
        let all = Skills::own(|_| true);
        for request in [
            "Name five fruits in alphabetical order, separated by commas.",
            "Give three rivers and their countries as CSV with the header river,country.",
            "Please write the word \"yes\" four times, separated by a hyphen, and nothing else.",
            "Paanch phal ke naam alphabetical order mein likho",
        ] {
            let picked = all.pick(request, false).map(|skill| skill.name.as_str());
            assert_eq!(picked, None, "{request}");
        }
        let acrostic =
            "Write an acrostic of the word LAMP: the first letters of its lines spell it.";
        assert!(!all
            .pick(acrostic, false)
            .is_some_and(|skill| skill.first == "run_code"));
        for request in [
            "Write \"strawberry\" backwards.",
            "Write the letters of the word planet in alphabetical order.",
            "List these names in alphabetical order: Zoe, Adam, Mia, Ben.",
            "List the prime numbers below 50.",
            "Give me the average of 3, 9 and 27.",
            "Make a chart of the average rain in Pune by month.",
        ] {
            let first = all.pick(request, false).map(|skill| skill.first.as_str());
            assert_eq!(first, Some("run_code"), "{request}");
        }
        // Whatever has a result that can be computed stays a task for a program.
        for task in crate::quality::tasks(7, 24) {
            use crate::quality::Area;
            if !matches!(task.area, Area::Form | Area::Code | Area::Knowledge) {
                assert!(!composes(&task.request), "{}", task.request);
            }
        }
    }

    #[test]
    fn every_skill_of_loki_can_be_read() {
        let all = Skills::own(|_| true);
        assert_eq!(all.all().len(), OWN.len());
        for skill in all.all() {
            assert!(skill.description.len() < 120, "{}", skill.name);
            assert!(
                skill.body.len() < 5000,
                "{}: {}",
                skill.name,
                skill.body.len()
            );
            assert!(!skill.about.is_empty(), "{}", skill.name);
        }
        let few = Skills::own(|tool| tool == "run_code");
        assert!(few.get("video").is_none() && few.get("Math").is_some());
    }

    #[test]
    fn requests_get_the_skill_for_them() {
        let all = Skills::own(|_| true);
        for (request, skill) in [
            ("Build me a landing page for a bakery in Pune", "web-design"),
            ("mere cafe ke liye ek website bana do", "web-design"),
            ("Make a snake game I can play in the browser", "web-app"),
            (
                "Build a page that splits a restaurant bill between friends",
                "web-app",
            ),
            (
                "Make a page with a tip calculator: bill, tip in percent, number of people",
                "web-app",
            ),
            ("Write a function that merges two sorted lists", "coding"),
            ("Write a calculator in Rust with tests", "coding"),
            ("Write a Python function for a calculator", "coding"),
            ("Fix the bug in src/parser.rs", "coding"),
            (
                "Which month had the highest revenue in sales.csv?",
                "data-analysis",
            ),
            ("What is 17.5% of 2,340,000?", "math"),
            (
                "Research the latest battery prices and compare the sources",
                "research",
            ),
            ("Write an email to my landlord about the heating", "writing"),
            (
                "Crop the photo to a square and make it black and white",
                "photo-editing",
            ),
            ("Make a 5 second intro video with my name", "video"),
            ("Summarize the attached contract", "documents"),
            (
                "How often does the letter r occur in strawberry?",
                "letters",
            ),
            ("Which date is 90 days after 3 May 2024?", "math"),
        ] {
            let picked = all.pick(request, false).map(|skill| skill.name.as_str());
            assert_eq!(picked, Some(skill), "{request}");
        }
        for request in [
            "What does HTML stand for?",
            "Hello!",
            "Who wrote Faust?",
            "What is the capital of France?",
            "Tell me a joke",
            "Make a Markdown table about bees",
        ] {
            let picked = all.pick(request, false).map(|skill| skill.name.as_str());
            assert_eq!(picked, None, "{request}");
        }
        let seen = all
            .pick("How many people are in this picture?", true)
            .unwrap();
        assert_eq!(seen.name, "image-reading");
    }

    #[test]
    fn skills_of_the_user_are_added() {
        let folder = crate::tools::files::tests::Temporary::new("skills");
        let text = "---\nname: brand-voice\ndescription: >\n  How texts of the company Zephyr\n  sound, for newsletters and announcements\n---\n\nWrite short.\n";
        folder.0.write("brand/SKILL.md", text).unwrap();
        folder
            .0
            .write(
                "math.md",
                "---\nname: math\ndescription: mine\n---\nAbacus.",
            )
            .unwrap();
        folder.0.write("notes.txt", "x").unwrap();
        let mut skills = Skills::own(|_| true);
        skills.add_folder(folder.0.root());
        assert_eq!(skills.get("math").unwrap().body, "Abacus.");
        let request = "Write the newsletters of the company Zephyr";
        let own = Skills(vec![skills.get("brand-voice").unwrap().clone()]);
        assert_eq!(own.pick(request, false).unwrap().body, "Write short.");
        assert!(own.pick("Write a poem", false).is_none());
    }
}
