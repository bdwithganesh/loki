//! What a table contains, in a few lines: its columns with the kind and range of their
//! values. A model that sees this needs neither guess names nor read all rows.

/// Different texts of a column that are counted.
const MOST: usize = 200;

#[derive(Debug, Default)]
struct Column {
    name: String,
    numbers: usize,
    least: f64,
    greatest: f64,
    empty: usize,
    /// Every number is a whole one and greater than the one before, as in a list of keys.
    rises: bool,
    different: Vec<String>,
}

/// Names of columns that hold the price of one piece, and how many pieces there were.
const PRICES: &[&str] = &["price", "rate", "fee", "preis", "precio", "prix"];
const COUNTS: &[&str] = &[
    "quantity", "qty", "count", "sold", "units", "pieces", "hours", "menge", "anzahl",
];

impl Column {
    /// Whether one of the words is in the name, as in `unit_price`.
    fn is_named(&self, words: &[&str]) -> bool {
        let name = self.name.to_lowercase();
        let mut parts = name.split(|c: char| !c.is_alphanumeric());
        parts.any(|part| words.contains(&part))
    }
}

#[derive(Debug)]
pub struct Table {
    columns: Vec<Column>,
    rows: usize,
}

/// The fields of the lines of a CSV file, quoted ones included.
fn records(text: &str, separator: char) -> Vec<Vec<String>> {
    let mut records = Vec::new();
    let mut record = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            '"' if quoted || field.is_empty() => quoted = !quoted,
            '\r' if !quoted => {}
            '\n' if !quoted => {
                record.push(std::mem::take(&mut field));
                records.push(std::mem::take(&mut record));
            }
            c if c == separator && !quoted => record.push(std::mem::take(&mut field)),
            c => field.push(c),
        }
    }
    if !field.is_empty() || !record.is_empty() {
        record.push(field);
        records.push(record);
    }
    records.retain(|record| record.len() > 1 || !record[0].trim().is_empty());
    records
}

impl Table {
    pub fn read(text: &str) -> Option<Self> {
        let first = text.lines().next()?;
        let count = |separator: &char| first.matches(*separator).count();
        let separator = [',', ';', '\t', '|'].into_iter().rev().max_by_key(count)?;
        let mut records = records(text, separator).into_iter();
        let names = records.next()?;
        if names.len() < 2 {
            return None;
        }
        let mut columns: Vec<Column> = names
            .into_iter()
            .map(|name| Column {
                name: name.trim().to_owned(),
                least: f64::INFINITY,
                greatest: f64::NEG_INFINITY,
                rises: true,
                ..Column::default()
            })
            .collect();
        let mut rows = 0;
        for record in records {
            rows += 1;
            for (at, column) in columns.iter_mut().enumerate() {
                let value = record.get(at).map_or("", |value| value.trim());
                if value.is_empty() {
                    column.empty += 1;
                } else if let Ok(number) = value.parse::<f64>() {
                    column.numbers += 1;
                    column.rises &= number > column.greatest && number.fract() == 0.0;
                    column.least = column.least.min(number);
                    column.greatest = column.greatest.max(number);
                } else if column.different.len() < MOST
                    && !column.different.iter().any(|known| known == value)
                {
                    column.different.push(value.to_owned());
                }
            }
        }
        Some(Self { columns, rows })
    }

    /// The columns in words, one per line.
    pub fn summary(&self) -> String {
        let mut text = format!("{} rows. The columns:", self.rows);
        for column in &self.columns {
            text.push_str(&format!("\n- {}: ", column.name));
            if column.numbers > 0 {
                text.push_str(&format!(
                    "numbers from {} to {}",
                    column.least, column.greatest
                ));
            }
            if !column.different.is_empty() {
                if column.numbers > 0 {
                    text.push_str(", but also texts: ");
                }
                let shown: Vec<_> = column
                    .different
                    .iter()
                    .take(12)
                    .map(String::as_str)
                    .collect();
                let more = column.different.len() - shown.len();
                let shown = shown.join(", ");
                text.push_str(&match (more, column.different.len() == MOST) {
                    (0, _) => shown,
                    (_, true) => format!("{shown} and very many others"),
                    (more, _) => format!("{shown} and {more} others"),
                });
            }
            if column.empty > 0 {
                text.push_str(&format!(" ({} empty)", column.empty));
            }
        }
        text
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// A program for this table, made of the columns and values that the request names.
    pub fn example(&self, path: &str, request: &str) -> Option<String> {
        let words: Vec<String> = request
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .map(str::to_lowercase)
            .collect();
        let named = |text: &str| {
            let text = text.to_lowercase();
            words.iter().any(|word| *word == text)
                || (text.contains(' ') && request.contains(&text))
        };
        let of = |column: &Column| format!("row[{:?}]", column.name);
        let sums: Vec<&Column> = self
            .columns
            .iter()
            .filter(|column| column.numbers == self.rows && self.rows > 0)
            .collect();
        let texts = self.columns.iter().filter(|column| column.numbers == 0);
        let mut rows = format!("csv({path:?})");
        let lower = request.to_lowercase();
        // The question itself says best which column is meant, then a definition before it.
        let question = lower
            .split_inclusive(['.', '\n', ';', '!'])
            .find(|part| part.contains('?'));
        let question = question.unwrap_or_default();
        let position = |text: &str, column: &Column| text.find(&column.name.to_lowercase());
        let values: Vec<&&Column> = sums.iter().filter(|column| !column.rises).collect();
        let in_question = values
            .iter()
            .rfind(|column| position(question, column).is_some());
        let product = [" times ", " * ", " × ", " multiplied by "]
            .iter()
            .find_map(|sign| {
                let (before, after) = lower.split_once(sign)?;
                let left = values
                    .iter()
                    .find(|column| before.ends_with(&column.name.to_lowercase()))?;
                let right = values
                    .iter()
                    .find(|column| after.starts_with(&column.name.to_lowercase()))?;
                Some(format!("{} * {}", of(left), of(right)))
            });
        let named_value = values
            .iter()
            .rfind(|column| position(&lower, column).is_some());
        let value = match (in_question, product, named_value) {
            (Some(column), ..) => of(column),
            (None, Some(product), _) => product,
            (None, None, Some(column)) => of(column),
            _ => {
                let last: &Column = values
                    .last()
                    .map(|column| **column)
                    .or(sums.last().copied())?;
                // Prices of one piece add up to nothing; what was sold at them does.
                match values.iter().find(|column| column.is_named(COUNTS)) {
                    Some(count) if last.is_named(PRICES) => {
                        format!("{} * {}", of(count), of(last))
                    }
                    _ => of(last),
                }
            }
        };
        let mut group = None;
        for column in texts {
            if let Some(chosen) = column.different.iter().find(|text| named(text)) {
                rows.push_str(&format!(".filter(row => {} === {chosen:?})", of(column)));
            } else if named(&column.name) || group.is_none() && column.different.len() > 1 {
                group = Some(column);
            }
        }
        let has = |signs: &[&str]| signs.iter().any(|sign| lower.contains(sign));
        let asks = |name: &str| {
            let words = question.split(|c: char| !c.is_alphanumeric() && c != '_');
            words.into_iter().any(|word| word == name.to_lowercase())
        };
        let grouped = group.is_some_and(|column: &Column| asks(&column.name));
        let least = has(&["lowest", "smallest", "cheapest", "least"]);
        let most = has(&["highest", "largest", "biggest", "greatest", "most"]);
        if (least || most)
            && !grouped
            && sums.iter().any(|column| column.rises && asks(&column.name))
        {
            let function = if least { "bottom" } else { "top" };
            return Some(format!("print({function}({rows}, row => {value}))"));
        }
        if has(&["how many", "number of", "count the"]) && !grouped {
            return Some(format!("print({rows}.length)"));
        }
        let one = if has(&["median"]) {
            Some("median")
        } else if has(&["average", "mean "]) {
            Some("mean")
        } else if rows.contains("filter") {
            Some("sum")
        } else {
            None
        };
        Some(match (one, group) {
            (Some(function), _) => format!("print({function}({rows}, row => {value}))"),
            (None, Some(group)) => {
                let totals = format!("totals({rows}, {:?}, row => {value})", group.name);
                match (most, least) {
                    (true, false) => format!("print(top({totals}))"),
                    (false, true) => format!("print(bottom({totals}))"),
                    _ => format!("print({totals})"),
                }
            }
            (None, None) => format!("print(sum({rows}, row => {value}))"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_are_described() {
        let text = "town;sales;note\nPune;120;\"a; b\"\nDelhi;340.5;\nPune;-90;x\n";
        let table = Table::read(text).unwrap();
        assert_eq!(
            table.summary(),
            "3 rows. The columns:\n- town: Pune, Delhi\n- sales: numbers from -90 to 340.5\n\
             - note: a; b, x (1 empty)"
        );
        assert_eq!(
            table.example("t.csv", "Which town sold most?").unwrap(),
            "print(top(totals(csv(\"t.csv\"), \"town\", row => row[\"sales\"])))"
        );
        assert_eq!(
            table.example("t.csv", "What are the sales of Pune?").unwrap(),
            "print(sum(csv(\"t.csv\").filter(row => row[\"town\"] === \"Pune\"), row => row[\"sales\"]))"
        );
        let text = "order,article,quantity,unit_price\n1,desk,3,2.5\n2,lamp,1,4.0\n3,desk,7,1.5\n";
        let table = Table::read(text).unwrap();
        let example = |request: &str| table.example("o.csv", request).unwrap();
        let sum = "print(sum(csv(\"o.csv\").filter(row => row[\"article\"] === \"desk\"), \
                   row => row[\"quantity\"] * row[\"unit_price\"]))";
        let defined = "The value of an order is quantity times unit_price.";
        assert_eq!(
            example(&format!("{defined} What are the orders for a desk worth?")),
            sum
        );
        assert_eq!(
            example(&format!("{defined} What is the median of unit_price?")),
            "print(median(csv(\"o.csv\"), row => row[\"unit_price\"]))"
        );
        assert_eq!(
            example(&format!("{defined} Which order has the highest value?")),
            "print(top(csv(\"o.csv\"), row => row[\"quantity\"] * row[\"unit_price\"]))"
        );
        assert_eq!(
            example("How many orders for a desk are there?"),
            "print(csv(\"o.csv\").filter(row => row[\"article\"] === \"desk\").length)"
        );
        // Nobody has said which column is meant: money is the count times the price.
        assert_eq!(
            example("What did each article bring in?"),
            "print(totals(csv(\"o.csv\"), \"article\", row => row[\"quantity\"] * row[\"unit_price\"]))"
        );
        assert!(Table::read("just a text\nwith lines").is_none());
    }
}
