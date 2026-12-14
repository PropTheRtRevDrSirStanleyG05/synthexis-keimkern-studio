//! Bounded, deterministic coding-task templates derived from the explicitly
//! development-only public coding corpus. These are practice helpers, not a
//! general code generator and not an independent evaluation set.

#[path = "pseudo_ai_coding_extra.rs"]
mod extra;

pub(super) fn development_task(n: &str, lang: Option<&str>) -> Option<String> {
    if let Some(code) = extra::development_task(n, lang) {
        return Some(code);
    }

    if n.contains("two-fer")
        || n.contains("two fer")
        || (n.contains("one for") && n.contains("one for me"))
    {
        return two_fer(lang.unwrap_or("python")).map(str::to_owned);
    }

    if n.contains("etch-a-sketch")
        || n.contains("sketchpad")
        || n.contains("16x16 grid")
        || n.contains("16×16 grid")
    {
        return Some(ETCH_A_SKETCH_HTML.to_owned());
    }

    if (n.contains("landing page")
        || (n.contains("complete web page") && n.contains("design brief")))
        && (n.contains("build") || n.contains("web page"))
    {
        return Some(LANDING_PAGE_HTML.to_owned());
    }

    if lang == Some("gdevelop") && (n.contains("double jump") || n.contains("double-jump")) {
        return Some(GDEVELOP_DOUBLE_JUMP.to_owned());
    }

    if lang == Some("gdscript")
        || n.contains("rotating icon")
        || n.contains("left/right input")
        || n.contains("up action moves")
    {
        if n.contains("rotate in circles")
            || n.contains("frame-processing callback")
            || n.contains("frame processing callback")
        {
            return Some(GDSCRIPT_ROTATE.to_owned());
        }
        if n.contains("left/right input")
            || n.contains("delta-scaled movement")
            || n.contains("up action moves")
        {
            return Some(GDSCRIPT_INPUT_MOVEMENT.to_owned());
        }
    }

    if lang == Some("rust") || n.contains("fill_vec") || n.contains("missing declaration keyword") {
        if n.contains("missing declaration keyword") || n.contains("variable x has the value 5") {
            return Some("let x = 5;".to_owned());
        }
        if n.contains("fill_vec") || n.contains("appends 88") || n.contains("22, 44, 66, 88") {
            return Some(RUST_FILL_VEC.to_owned());
        }
    }

    None
}

fn two_fer(lang: &str) -> Option<&'static str> {
    Some(match lang {
        "python" => "def two_fer(name=\"you\"):\n    return f\"One for {name}, one for me.\"",
        "javascript" => "function twoFer(name = \"you\") {\n  return `One for ${name}, one for me.`;\n}",
        "typescript" => "function twoFer(name: string = \"you\"): string {\n  return `One for ${name}, one for me.`;\n}",
        "rust" => "pub fn two_fer(name: Option<&str>) -> String {\n    format!(\"One for {}, one for me.\", name.unwrap_or(\"you\"))\n}",
        "gdscript" => "func two_fer(name: String = \"you\") -> String:\n\treturn \"One for %s, one for me.\" % name",
        "go" => "// An empty name represents an omitted name in Go's string-only API.\nfunc TwoFer(name string) string {\n    if name == \"\" {\n        name = \"you\"\n    }\n    return \"One for \" + name + \", one for me.\"\n}",
        "java" => "static String twoFer() {\n    return twoFer(\"you\");\n}\n\nstatic String twoFer(String name) {\n    return \"One for \" + name + \", one for me.\";\n}",
        "c" => "#include <stddef.h>\n#include <stdio.h>\n\nvoid two_fer(char *out, size_t out_size, const char *name) {\n    const char *person = (name == NULL || name[0] == '\\0') ? \"you\" : name;\n    (void)snprintf(out, out_size, \"One for %s, one for me.\", person);\n}",
        "cpp" => "#include <string>\n\nstd::string two_fer(const std::string& name = \"you\") {\n    return \"One for \" + name + \", one for me.\";\n}",
        "csharp" => "static string TwoFer(string name = \"you\") => $\"One for {name}, one for me.\";",
        "ruby" => "def two_fer(name = \"you\")\n  \"One for #{name}, one for me.\"\nend",
        "php" => "function twoFer(?string $name = null): string {\n    $name ??= 'you';\n    return \"One for {$name}, one for me.\";\n}",
        "swift" => "func twoFer(_ name: String? = nil) -> String {\n    \"One for \\(name ?? \\\"you\\\"), one for me.\"\n}",
        "kotlin" => "fun twoFer(name: String = \"you\"): String = \"One for $name, one for me.\"",
        "bash" => "two_fer() {\n  local name=\"${1:-you}\"\n  printf 'One for %s, one for me.' \"$name\"\n}",
        _ => return None,
    })
}

const RUST_FILL_VEC: &str =
    "fn fill_vec(mut vec: Vec<i32>) -> Vec<i32> {\n    vec.push(88);\n    vec\n}";

const GDSCRIPT_ROTATE: &str = "extends Sprite2D\n\n@export var rotation_speed: float = 2.0\n\nfunc _process(delta: float) -> void:\n\trotation += rotation_speed * delta";

const GDSCRIPT_INPUT_MOVEMENT: &str = "extends Sprite2D\n\n@export var rotation_speed: float = 2.0\n@export var move_speed: float = 400.0\n\nfunc _process(delta: float) -> void:\n\tvar turn_axis: float = Input.get_axis(\"ui_left\", \"ui_right\")\n\tvar moving_forward: bool = Input.is_action_pressed(\"ui_up\")\n\tapply_controls(turn_axis, moving_forward, delta)\n\nfunc apply_controls(turn_axis: float, moving_forward: bool, delta: float) -> void:\n\trotation += turn_axis * rotation_speed * delta\n\tif moving_forward:\n\t\tposition += Vector2.UP.rotated(rotation) * move_speed * delta";

const GDEVELOP_DOUBLE_JUMP: &str = "GDevelop visual event-sheet recipe (static/manual; replace Player and input names with the project's names):\n\nScene variable: JumpCount (number).\n\nEvent 1 — initialize:\n  Condition: At the beginning of the scene\n  Action: Change scene variable JumpCount to 0\n\nEvent 2 — reset on landing (place before the jump event):\n  Condition: Player's Platformer character behavior is on the floor\n  Action: Change scene variable JumpCount to 0\n\nEvent 3 — allow at most two jumps:\n  Conditions: Space/jump input is pressed (trigger once); scene variable JumpCount < 2\n  Actions: Simulate the jump input for Player's Platformer character behavior; add 1 to scene variable JumpCount\n\nThis describes native Conditions/Actions, not JavaScript Code-event syntax or validated GDevelop project JSON.";

const LANDING_PAGE_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Product landing page</title>
  <style>
    :root {
      /* Replace these starter tokens with the palette and type from the design brief. */
      --ink: #172033;
      --muted: #536078;
      --accent: #3157c8;
      --surface: #f4f6fb;
      --paper: #ffffff;
      --space: clamp(1rem, 4vw, 3rem);
      font-family: system-ui, sans-serif;
      color: var(--ink);
      background: var(--surface);
    }
    * { box-sizing: border-box; }
    body { margin: 0; line-height: 1.55; }
    .wrap { width: min(70rem, calc(100% - 2rem)); margin-inline: auto; }
    header, footer { padding: 1rem 0; }
    nav { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 1rem; }
    nav a, .button { color: var(--accent); }
    .hero { display: grid; grid-template-columns: 1.2fr 0.8fr; gap: var(--space); align-items: center; padding-block: clamp(3rem, 9vw, 7rem); }
    .hero h1 { max-width: 12ch; margin: 0 0 1rem; font-size: clamp(2.5rem, 7vw, 5rem); line-height: 1.02; }
    .hero p, .feature p { color: var(--muted); }
    .button { display: inline-block; padding: 0.8rem 1.1rem; border-radius: 0.5rem; background: var(--paper); font-weight: 700; text-decoration: none; }
    .panel, .feature { padding: var(--space); border-radius: 1rem; background: var(--paper); }
    .features { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; padding-bottom: var(--space); }
    footer { color: var(--muted); border-top: 1px solid #d7dce7; }
    @media (max-width: 700px) { .hero { grid-template-columns: 1fr; } .features { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header class="wrap">
    <nav aria-label="Main navigation"><strong>Brand</strong><a href="#features">Features</a><a href="#contact">Contact</a></nav>
  </header>
  <main class="wrap">
    <section class="hero" aria-labelledby="hero-title">
      <div><p>INTRODUCING</p><h1 id="hero-title">A clear promise for your next big idea.</h1><p>Explain the product's main benefit in one concise sentence, then invite visitors to learn more.</p><a class="button" href="#features">Explore the features</a></div>
      <div class="panel" aria-label="Image placeholder"><p>Add the supplied artwork or product image here.</p></div>
    </section>
    <section id="features" aria-labelledby="features-title">
      <h2 id="features-title">Made to help you move forward</h2>
      <div class="features">
        <article class="feature"><h3>Simple</h3><p>Describe the first useful benefit.</p></article>
        <article class="feature"><h3>Flexible</h3><p>Describe the second useful benefit.</p></article>
        <article class="feature"><h3>Reliable</h3><p>Describe the third useful benefit.</p></article>
      </div>
    </section>
    <section id="contact" class="panel"><h2>Ready to get started?</h2><p>Replace this copy with the call to action from the brief.</p><a class="button" href="mailto:hello@example.com">Get in touch</a></section>
  </main>
  <footer class="wrap"><small>© Brand. Replace with the required footer details.</small></footer>
</body>
</html>"##;

const ETCH_A_SKETCH_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Browser Sketchpad</title>
  <style>
    body { max-width: 44rem; margin: 2rem auto; padding: 0 1rem; font: 1rem/1.5 system-ui, sans-serif; }
    .controls { display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: end; margin-bottom: 1rem; }
    label { display: grid; gap: 0.25rem; }
    .canvas { width: min(90vw, 480px); aspect-ratio: 1; display: grid; grid-template-columns: repeat(var(--grid-size, 16), minmax(0, 1fr)); border: 1px solid #555; touch-action: none; }
    .cell { min-width: 0; background: white; border: 1px solid #e5e7eb; }
    .cell.drawn { background: #222; }
  </style>
</head>
<body>
  <main>
    <h1>Sketchpad</h1>
    <div class="controls">
      <label for="grid-size">Grid size (1–100)<input id="grid-size" type="number" min="1" max="100" value="16"></label>
      <button id="resize" type="button">Resize grid</button>
    </div>
    <div id="grid" class="canvas" role="grid" aria-label="Drawing grid"></div>
  </main>
  <script>
    const grid = document.querySelector("#grid");
    const sizeInput = document.querySelector("#grid-size");
    function buildGrid(requestedSize) {
      const parsed = Number.parseInt(requestedSize, 10);
      const size = Number.isFinite(parsed) ? Math.max(1, Math.min(100, parsed)) : 16;
      grid.replaceChildren();
      grid.style.setProperty("--grid-size", String(size));
      for (let i = 0; i < size * size; i++) {
        const cell = document.createElement("div");
        cell.className = "cell";
        cell.setAttribute("role", "gridcell");
        cell.addEventListener("pointerenter", () => cell.classList.add("drawn"));
        cell.addEventListener("pointerdown", () => cell.classList.add("drawn"));
        grid.append(cell);
      }
    }
    document.querySelector("#resize").addEventListener("click", () => buildGrid(sizeInput.value));
    buildGrid(16);
  </script>
</body>
</html>"##;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pseudo_ai::PseudoEngine;

    #[test]
    fn two_fer_has_bounded_templates_for_major_languages() {
        for lang in [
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
        ] {
            let code = two_fer(lang).unwrap_or_else(|| panic!("missing {lang}"));
            assert!(code.contains("One for"), "{lang}: {code}");
            assert!(code.contains("one for me"), "{lang}: {code}");
        }
        assert!(two_fer("sql").is_none());
    }

    #[test]
    fn development_task_prompts_route_to_specific_templates() {
        let engine = PseudoEngine::with_builtins();
        let cases = [
            ("Implement a function that returns the phrase 'One for {name}, one for me.' when a name is given and uses 'you' when it is omitted.", "One for"),
            ("Repair the beginner Rust program by adding the missing declaration keyword so the variable x has the value 5 and can be printed.", "let x = 5;"),
            ("Fix fill_vec so it appends 88 to the supplied vector and returns the resulting vector.", "vec.push(88)"),
            ("Create a Sprite2D scene and attach a GDScript that makes the Godot icon rotate in circles using the node's frame-processing callback.", "_process(delta: float)"),
            ("Extend the rotating icon script so left/right input controls rotation and the up action moves the icon forward, using delta-scaled movement.", "Input.get_axis"),
            ("Modify a GDevelop platformer so the player can perform a double jump.", "JumpCount < 2"),
            ("Build a complete web page from the design brief: structure its main sections and footer, then style the layout with the supplied palette, typography, and relative spacing.", "<footer"),
            ("Build a browser sketchpad with a 16x16 grid created by JavaScript, hover-to-draw behavior, and a button that replaces the grid with a user-selected size while keeping the same total drawing area.", "pointerenter"),
        ];
        for (prompt, expected) in cases {
            let normalized = prompt.to_lowercase();
            let lang = super::super::detect_lang(&normalized);
            let found = development_task(&normalized, lang)
                .unwrap_or_else(|| panic!("no development template for: {prompt}"));
            assert!(
                found.contains(expected),
                "expected {expected:?} in response to {prompt:?}"
            );
            assert!(
                engine.answer(prompt).is_some(),
                "engine did not answer: {prompt}"
            );
        }
    }
}
