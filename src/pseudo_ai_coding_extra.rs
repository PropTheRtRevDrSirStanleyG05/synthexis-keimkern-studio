//! Original, bounded practice templates for common coding tasks. These prompts
//! are local smoke probes, not sourced benchmark items or independent scores.

pub(super) fn development_task(n: &str, lang: Option<&str>) -> Option<String> {
    let asks_for_code = [
        "write",
        "implement",
        "create",
        "build",
        "function",
        "program",
        "code",
    ]
    .iter()
    .any(|word| n.contains(word));
    if !asks_for_code {
        return None;
    }

    let lang = lang.unwrap_or("python");
    if n.contains("greatest common divisor")
        || n.contains("greatest-common-divisor")
        || n.split_whitespace().any(|word| word == "gcd")
    {
        return gcd_template(lang).map(str::to_owned);
    }
    if n.contains("count vowels")
        || n.contains("count the vowels")
        || n.contains("count english vowels")
        || n.contains("number of vowels")
        || n.contains("count_vowels")
    {
        return count_vowels_template(lang).map(str::to_owned);
    }
    None
}

fn gcd_template(lang: &str) -> Option<&'static str> {
    Some(match lang {
        "python" => {
            r#"def gcd(a, b):
    while b != 0:
        a, b = b, a % b
    return a"#
        }
        "javascript" => {
            r#"function gcd(a, b) {
  a = Math.abs(a); b = Math.abs(b);
  while (b !== 0) [a, b] = [b, a % b];
  return a;
}"#
        }
        "typescript" => {
            r#"function gcd(a: number, b: number): number {
  a = Math.abs(a); b = Math.abs(b);
  while (b !== 0) [a, b] = [b, a % b];
  return a;
}"#
        }
        "rust" => {
            r#"fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}"#
        }
        "gdscript" => {
            r#"func gcd(a: int, b: int) -> int:
	while b != 0:
		var remainder: int = a % b
		a = b
		b = remainder
	return a"#
        }
        "go" => {
            r#"func gcd(a int, b int) int {
    for b != 0 {
        a, b = b, a%b
    }
    return a
}"#
        }
        "java" => {
            r#"static int gcd(int a, int b) {
    while (b != 0) {
        int remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}"#
        }
        "c" | "cpp" => {
            r#"int gcd(int a, int b) {
    while (b != 0) {
        int remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}"#
        }
        "csharp" => {
            r#"static int Gcd(int a, int b) {
    while (b != 0) {
        int remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}"#
        }
        "ruby" => {
            r#"def gcd(a, b)
  a, b = b, a % b while b != 0
  a
end"#
        }
        "php" => {
            r#"function gcd(int $a, int $b): int {
    while ($b !== 0) {
        [$a, $b] = [$b, $a % $b];
    }
    return $a;
}"#
        }
        "swift" => {
            r#"func gcd(_ a: Int, _ b: Int) -> Int {
    var (a, b) = (abs(a), abs(b))
    while b != 0 {
        let remainder = a % b
        a = b
        b = remainder
    }
    return a
}"#
        }
        "kotlin" => {
            r#"fun gcd(a: Long, b: Long): Long {
    var x = kotlin.math.abs(a)
    var y = kotlin.math.abs(b)
    while (y != 0L) {
        val remainder = x % y
        x = y
        y = remainder
    }
    return x
}"#
        }
        "bash" => {
            r#"gcd() {
  local a=$1 b=$2 remainder
  while (( b != 0 )); do
    remainder=$((a % b))
    a=$b
    b=$remainder
  done
  printf '%d\n' "$a"
}"#
        }
        _ => return None,
    })
}

fn count_vowels_template(lang: &str) -> Option<&'static str> {
    Some(match lang {
        "python" => {
            r#"def count_vowels(text):
    return sum(char.lower() in "aeiou" for char in text)"#
        }
        "javascript" => {
            r#"function countVowels(text) {
  let count = 0;
  for (const char of text.toLowerCase()) {
    if ("aeiou".includes(char)) count++;
  }
  return count;
}"#
        }
        "typescript" => {
            r#"function countVowels(text: string): number {
  let count = 0;
  for (const char of text.toLowerCase()) {
    if ("aeiou".includes(char)) count++;
  }
  return count;
}"#
        }
        "rust" => {
            r#"fn count_vowels(text: &str) -> usize {
    text.chars().filter(|c| "aeiouAEIOU".contains(*c)).count()
}"#
        }
        "gdscript" => {
            r#"func count_vowels(text: String) -> int:
	var count := 0
	for character in text.to_lower():
		if "aeiou".contains(character):
			count += 1
	return count"#
        }
        "go" => {
            r#"import "strings"

func countVowels(text string) int {
    count := 0
    for _, character := range strings.ToLower(text) {
        if strings.ContainsRune("aeiou", character) { count++ }
    }
    return count
}"#
        }
        "java" => {
            r#"static int countVowels(String text) {
    int count = 0;
    for (int i = 0; i < text.length(); i++) {
        if ("aeiou".indexOf(Character.toLowerCase(text.charAt(i))) >= 0) count++;
    }
    return count;
}"#
        }
        "c" => {
            r#"#include <ctype.h>
#include <stddef.h>

size_t count_vowels(const char *text) {
    size_t count = 0;
    for (const unsigned char *p = (const unsigned char *)text; *p; p++) {
        int c = tolower(*p);
        if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') count++;
    }
    return count;
}"#
        }
        "cpp" => {
            r#"#include <cctype>
#include <cstddef>
#include <string>

std::size_t countVowels(const std::string& text) {
    std::size_t count = 0;
    for (unsigned char ch : text) {
        char lower = static_cast<char>(std::tolower(ch));
        if (lower == 'a' || lower == 'e' || lower == 'i' || lower == 'o' || lower == 'u') count++;
    }
    return count;
}"#
        }
        "csharp" => {
            r#"static int CountVowels(string text) {
    int count = 0;
    foreach (char ch in text) {
        if ("aeiouAEIOU".IndexOf(ch) >= 0) count++;
    }
    return count;
}"#
        }
        "ruby" => {
            r#"def count_vowels(text)
  text.count("aeiouAEIOU")
end"#
        }
        "php" => {
            r#"function countVowels(string $text): int {
    preg_match_all('/[aeiou]/i', $text, $matches);
    return count($matches[0]);
}"#
        }
        "swift" => {
            r#"func countVowels(_ text: String) -> Int {
    text.lowercased().filter { "aeiou".contains($0) }.count
}"#
        }
        "kotlin" => {
            r#"fun countVowels(text: String): Int = text.count { it.lowercaseChar() in "aeiou" }"#
        }
        "bash" => {
            r#"count_vowels() {
  local text=${1-} count=0 i character
  for ((i = 0; i < ${#text}; i++)); do
    character=${text:i:1}
    case "$character" in [aeiouAEIOU]) ((count += 1));; esac
  done
  printf '%d\n' "$count"
}"#
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::development_task;
    use crate::pseudo_ai::PseudoEngine;

    const LANGUAGES: [&str; 15] = [
        "python",
        "javascript",
        "typescript",
        "rust",
        "gdscript",
        "go",
        "java",
        "c",
        "cpp",
        "csharp",
        "ruby",
        "php",
        "swift",
        "kotlin",
        "bash",
    ];

    #[test]
    fn common_task_templates_cover_supported_language_set() {
        for language in LANGUAGES {
            assert!(
                gcd_for(language).is_some(),
                "missing gcd template: {language}"
            );
            assert!(
                vowels_for(language).is_some(),
                "missing vowel template: {language}"
            );
        }
        assert!(development_task("write a SQL function for gcd", Some("sql")).is_none());
    }

    fn gcd_for(language: &str) -> Option<String> {
        let prompt =
            format!("Write a {language} function to compute the GCD of two non-negative integers.");
        development_task(&prompt.to_lowercase(), Some(language))
    }

    fn vowels_for(language: &str) -> Option<String> {
        let prompt = format!("Implement a {language} function to count English vowels (a, e, i, o, u) case-insensitively.");
        development_task(&prompt.to_lowercase(), Some(language))
    }

    #[test]
    fn common_task_prompts_use_the_real_pseudo_engine_route() {
        let engine = PseudoEngine::with_builtins();
        for (prompt, expected) in [
            (
                "Write a Rust function to compute the GCD of two non-negative integers.",
                "fn gcd",
            ),
            (
                "Implement a Python function to count English vowels case-insensitively.",
                "count_vowels",
            ),
            (
                "Create a JavaScript function to count the vowels a, e, i, o, and u.",
                "countVowels",
            ),
        ] {
            let answer = engine
                .answer(prompt)
                .unwrap_or_else(|| panic!("no answer: {prompt}"));
            assert_eq!(answer.mechanism, "development-code-template");
            assert!(
                answer.text.contains(expected),
                "{}: {}",
                prompt,
                answer.text
            );
        }
    }
}
