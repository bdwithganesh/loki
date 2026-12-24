//! One-line programs for frequent questions, with the dates, words and numbers of the
//! request in them. A model that sees a program of the right kind adapts it; a small one that
//! sees none invents functions that do not exist.

/// Words of a request, of which each group must occur, and a program for it. The names in
/// braces are filled in, see [`Values`]; without them there is no example.
const RECIPES: &[(&[&[&str]], &str)] = &[
    (
        &[
            &["remainder", "modulo", " mod "],
            &["^", "**", " to the power of "],
        ],
        "print(powmod({power}, {by}))",
    ),
    (
        &[&[
            "monday to friday",
            "working day",
            "business day",
            "workday",
            "weekdays",
        ]],
        r#"let n = 0; for (let d = {date}; d <= {date2}; d = addDays(d, 1)) if (!["Saturday", "Sunday"].includes(weekday(d))) n++; print(n)"#,
    ),
    (
        &[&["day of the week", "what day", "which day", "weekday"]],
        "print(weekday({date}))",
    ),
    (
        &[&["day", "week"], &["after", "from now", "later"]],
        "print(addDays({date}, {days}))",
    ),
    (
        &[&["day", "week"], &["before", "ago", "earlier"]],
        "print(addDays({date}, -{days}))",
    ),
    (
        &[&[
            "how many days",
            "how many weeks",
            "days between",
            "how long",
            "days are there",
        ]],
        "print(daysBetween({date}, {date2}))",
    ),
    (
        &[&["backwards", "reverse"]],
        r#"print([...{text}].reverse().join(""))"#,
    ),
    (
        &[&["letter number"]],
        r#"print({list}.map(word => word[{n} - 1]).join(""))"#,
    ),
    (
        &[
            &["letter", "character"],
            &["how many", "how often", "count"],
        ],
        "print([...{text}].filter(letter => letter === {letter}).length)",
    ),
    (
        &[
            &["word"],
            &["how many times", "how often", "count"],
            &["\n"],
        ],
        r#"print(question.slice(question.indexOf("\n")).split(/\W+/).filter(word => word === {text}).length)"#,
    ),
    (
        &[&["sort", "alphabet", "a to z", "in order"], &["number"]],
        r#"const all = {list}.sort(); print(all); print("number {n}: " + all[{n} - 1])"#,
    ),
    (
        &[&["sort", "alphabet", "a to z", "in order"]],
        "print({list}.sort())",
    ),
    (&[&["median"]], "print(median({list}))"),
    (&[&["average", "mean of"]], "print(mean({list}))"),
    (
        &[&["add these", "add up", "sum of", "total of"]],
        "print(sum({list}))",
    ),
    (
        &[&[
            "calculate",
            "compute",
            "work out",
            "evaluate",
            "what is",
            "how much is",
            "what's",
            "kitna",
        ]],
        "print({expression})",
    ),
];

const MONTHS: [&str; 12] = [
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
];

/// What the request contains that a program needs.
struct Values {
    dates: Vec<String>,
    /// Texts in quotes: the longest, and one of a single letter.
    text: Option<String>,
    letter: Option<String>,
    /// The longest list with commas, as an array.
    list: Option<String>,
    /// The number after the word "number", and that before "days" or "weeks".
    n: Option<u32>,
    days: Option<u32>,
    /// Base and exponent of a power, and the number after "by" or "modulo".
    power: Option<String>,
    by: Option<String>,
    expression: Option<String>,
}

impl Values {
    fn of(request: &str) -> Self {
        let words: Vec<&str> = request
            .split(|c: char| !c.is_alphanumeric() && c != '-')
            .filter(|word| !word.is_empty())
            .collect();
        let quoted: Vec<&str> = request.split(['"', '“', '”']).skip(1).step_by(2).collect();
        let quoted = quoted
            .iter()
            .filter(|text| !text.contains(['\n', ':']) && !text.is_empty());
        let single = |text: &&&str| text.chars().count() == 1;
        let written = |text: &&str| format!("{text:?}");
        let number = words.windows(2).find_map(|two| {
            (two[0].eq_ignore_ascii_case("number")).then(|| two[1].parse().ok())?
        });
        let days = words.windows(2).find_map(|two| {
            let by = match two[1].to_ascii_lowercase().as_str() {
                "day" | "days" => 1,
                "week" | "weeks" => 7,
                _ => return None,
            };
            Some(two[0].parse::<u32>().ok()?.saturating_mul(by))
        });
        Self {
            dates: dates(&words),
            text: quoted
                .clone()
                .filter(|text| !single(text))
                .max_by_key(|text| text.len())
                .map(written),
            letter: quoted.clone().find(single).map(written),
            list: list(request),
            n: number,
            days,
            power: power(request),
            by: words.windows(2).rev().find_map(|two| {
                let by = ["by", "mod", "modulo"].contains(&two[0].to_ascii_lowercase().as_str());
                (by && two[1].parse::<u64>().is_ok()).then(|| two[1].to_owned())
            }),
            expression: expression(request),
        }
    }

    /// The program with its values, if the request has them all.
    fn fill(&self, code: &str) -> Option<String> {
        let date = |at: usize| self.dates.get(at).map(|date| format!("{date:?}"));
        let slots = [
            ("{date}", date(0)),
            ("{date2}", date(1)),
            ("{text}", self.text.clone()),
            ("{letter}", self.letter.clone()),
            ("{list}", self.list.clone()),
            ("{n}", self.n.map(|n| n.to_string())),
            ("{days}", self.days.map(|days| days.to_string())),
            ("{power}", self.power.clone()),
            ("{by}", self.by.clone()),
            ("{expression}", self.expression.clone()),
        ];
        let mut code = code.to_owned();
        for (slot, value) in slots {
            if code.contains(slot) {
                code = code.replace(slot, &value?);
            }
        }
        Some(code)
    }
}

/// `10^30` as `10, 30`.
fn power(request: &str) -> Option<String> {
    let request = request.replace("**", "^").replace(" to the power of ", "^");
    let (before, after) = request.split_once('^')?;
    let before = before
        .trim_end()
        .rsplit(|c: char| !c.is_ascii_digit())
        .next()?;
    let after = after
        .trim_start()
        .split(|c: char| !c.is_ascii_digit())
        .next()?;
    (!before.is_empty() && !after.is_empty()).then(|| format!("{before}, {after}"))
}

/// The longest term of numbers and signs, such as `446 × 60 − 4959 ÷ 32`.
fn expression(request: &str) -> Option<String> {
    let fits = |c: char| c.is_ascii_digit() || " .,+-−–*/×·÷()".contains(c);
    let parts = request.split(|c: char| !fits(c));
    let term = parts.max_by_key(|part| part.chars().filter(char::is_ascii_digit).count())?;
    let term = term.trim_matches([' ', '.', ',', '-', '–', '+', '*']);
    let mut code = String::new();
    let characters: Vec<char> = term.chars().collect();
    for (at, c) in characters.iter().enumerate() {
        match c {
            '×' | '·' => code.push('*'),
            '÷' => code.push('/'),
            '−' | '–' => code.push('-'),
            // Between thousands.
            ',' => {
                let after = characters[at + 1..]
                    .iter()
                    .take_while(|c| c.is_ascii_digit())
                    .count();
                if after != 3 {
                    return None;
                }
            }
            c => code.push(*c),
        }
    }
    // Dates and telephone numbers have no spaces around their signs.
    let signs = [" + ", " - ", " * ", " / "]
        .iter()
        .map(|sign| code.matches(sign).count());
    let exact = |number: &str| {
        let digits = number.trim_start_matches('0').len();
        digits <= 15 && (number.len() == digits || number.starts_with("0.") || number == "0")
    };
    let mut numbers = code.split(|c: char| !c.is_ascii_digit() && c != '.');
    // Two signs or two numbers after each other are no term.
    let bare = code.replace(['(', ')'], " ");
    let mut parts = bare.split_whitespace();
    let sign = |part: &str| part.len() == 1 && "+-*/".contains(part);
    let turns = (0..)
        .zip(parts.by_ref())
        .all(|(at, part)| sign(part) == (at % 2 == 1));
    let good = signs.sum::<usize>() > 0
        && turns
        && code.matches('(').count() <= 8
        && !code.contains("()")
        && code.matches('(').count() == code.matches(')').count()
        && numbers.all(|number| number.is_empty() || exact(number));
    good.then_some(code)
}

/// Dates such as `12 May 2020`, `May 12, 2020` and `2020-05-12`.
fn dates(words: &[&str]) -> Vec<String> {
    let month = |word: &str| {
        let word = word.to_ascii_lowercase();
        let known = MONTHS.iter().position(|month| word.starts_with(month))?;
        (word.len() == 3 || word.len() > 3 && word.chars().all(|c| c.is_ascii_alphabetic()))
            .then_some(known + 1)
    };
    let day = |word: &str| {
        let number = word.trim_end_matches(|c: char| c.is_ascii_alphabetic());
        number
            .parse::<u32>()
            .ok()
            .filter(|day| (1..=31).contains(day))
    };
    let year = |word: &str| word.parse::<u32>().ok().filter(|_| word.len() == 4);
    let mut found = Vec::new();
    for (at, word) in words.iter().enumerate() {
        let parts: Vec<&str> = word.split('-').collect();
        let numbers = parts.iter().all(|part| part.parse::<u32>().is_ok());
        if let ([year, month, day], true) = (&parts[..], numbers) {
            if (year.len(), month.len(), day.len()) == (4, 2, 2) {
                found.push((*word).to_owned());
            }
        }
        if let Some([a, b, c]) = words.get(at..at + 3) {
            let date = match (day(a), month(b), year(c), month(a), day(b)) {
                (Some(day), Some(month), Some(year), ..) => Some((year, month, day)),
                (_, _, Some(year), Some(month), Some(day)) => Some((year, month, day)),
                _ => None,
            };
            if let Some((year, month, day)) = date {
                found.push(format!("{year}-{month:02}-{day:02}"));
            }
        }
    }
    found
}

/// The longest list of words or numbers with commas between them.
fn list(request: &str) -> Option<String> {
    let mut best: Vec<&str> = Vec::new();
    for line in request.lines() {
        let parts: Vec<&str> = line.split(',').collect();
        let mut items: Vec<&str> = Vec::new();
        for (at, part) in parts.iter().enumerate() {
            let part = part.trim();
            // The list may begin after some words, and others may follow its last item.
            let first = part.rsplit([':', '?', '.', ' ']).next().unwrap_or_default();
            let last = part
                .trim_start_matches("and ")
                .split([' ', '?'])
                .next()
                .unwrap_or_default();
            if at == 0 {
                items.push(first);
            } else if at + 1 == parts.len() {
                items.push(last.trim_end_matches('.'));
            } else {
                items.push(part);
            }
        }
        if items.len() > best.len() {
            best = items;
        }
    }
    let good = |item: &&str| !item.is_empty() && !item.contains([' ', '"', ':', '?']);
    if best.len() < 3 || best.len() > 60 || !best.iter().all(good) {
        return None;
    }
    let numbers = best.iter().all(|item| item.parse::<f64>().is_ok());
    let item = |item: &&str| {
        if numbers {
            (*item).to_owned()
        } else {
            format!("{item:?}")
        }
    };
    Some(format!(
        "[{}]",
        best.iter().map(item).collect::<Vec<_>>().join(", ")
    ))
}

/// Up to two programs of the kind that the request needs.
pub(crate) fn for_request(request: &str) -> Vec<String> {
    let lower = request.to_lowercase();
    let fits = |groups: &&[&[&str]]| {
        groups
            .iter()
            .all(|group| group.iter().any(|sign| lower.contains(sign)))
    };
    let values = Values::of(request);
    let programs = RECIPES.iter().filter(|(groups, _)| fits(groups));
    programs
        .filter_map(|(_, code)| values.fill(code))
        .take(2)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::code::Sandbox;

    #[test]
    fn programs_get_the_values_of_the_request() {
        let result = |request: &str| {
            let code = for_request(request).into_iter().next().unwrap_or_default();
            let code = format!("globalThis.question = {request:?};\n{code}");
            Sandbox::Here.run(&code, None, false).text
        };
        assert_eq!(
            result("Which day of the week was May 12, 2020?"),
            "Tuesday\n"
        );
        assert_eq!(
            result("What date is 3 weeks after 2 August 2023?"),
            "2023-08-23\n"
        );
        assert_eq!(
            result("What date was 3 days before 2023-08-02?"),
            "2023-07-30\n"
        );
        assert_eq!(
            result("How many days are there from 28 February 2024 to 1st March 2024?"),
            "2\n"
        );
        assert_eq!(
            result("How many working days are there from 1 May 2024 to 12 May 2024?"),
            "8\n"
        );
        assert_eq!(result("Write \"banana\" backwards."), "ananab\n");
        assert_eq!(
            result("How many times is the letter \"a\" in \"banana\"?"),
            "3\n"
        );
        assert_eq!(
            result("How often does the word \"so\" occur here?\n\nso and so, or not so"),
            "3\n"
        );
        assert_eq!(
            result("Take letter number 2 of each: pear, fig, kiwi. Show it."),
            "eii\n"
        );
        assert_eq!(
            result("Sort these. Which one is number 2? pear, fig, kiwi End with a line"),
            "[\"fig\",\"kiwi\",\"pear\"]\nnumber 2: kiwi\n"
        );
        assert_eq!(
            result("Add these numbers: 1, 2.5, -3, 10. Say only the sum."),
            "10.5\n"
        );
        assert_eq!(
            result("Calculate 446 × 60 − 4959 ÷ 32, rounded to two places."),
            "26605.03125\n"
        );
        assert_eq!(result("What is (1,250 + 0.5) * 2?"), "2501\n");
        assert_eq!(
            result("What is the remainder of 10^30 when divided by 151?"),
            "8\n"
        );
        assert!(for_request("What is 2024-05-12 for a day?").is_empty());
        assert!(for_request("What is the number 040 - 123 456 for?").is_empty());
        assert!(for_request("What does a kilo of rice cost?").is_empty());
        assert!(for_request("Which day of the week is best for a run?").is_empty());
    }
}
